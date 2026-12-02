"""POST /redact through the real app. All values are synthetic."""

import logging
from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.security.auth import create_access_token
from taxlens.storage.models import User
from tests.pii import aadhaar

PAN, AADHAAR, GSTIN = "AAAPZ1234C", aadhaar("29990000111"), "29AAAPZ1234C1Z5"
PARAGRAPH = (
    f"Form 16: Smt. Lakshmi Narayanan (PAN {PAN}, Aadhaar {AADHAAR}), phone +91 99999 00000, "
    f"lakshmi.n@example.com, A/c No. 001122334455, IFSC SBIN0009999. Vendor GSTIN {GSTIN}. "
    "TDS u/s 192 on ₹14,00,000."
)
ORIGINALS = [
    *("Lakshmi", "Narayanan", PAN, AADHAAR, AADHAAR.replace(" ", ""), "99999 00000"),
    *("lakshmi.n", "001122334455", "SBIN0009999", GSTIN),
]


@pytest.fixture
def client(api_app: FastAPI, auth_headers: dict[str, str]) -> TestClient:
    return TestClient(api_app, headers=auth_headers)


def test_no_token_is_a_401_and_the_text_is_not_echoed(api_app: FastAPI) -> None:
    r = TestClient(api_app).post("/redact", json={"text": PARAGRAPH})
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == 'Bearer scope="redact"'
    assert [value for value in ORIGINALS if value in r.text] == []


def test_without_the_redact_scope_it_is_a_403(
    api_app: FastAPI, make_user: Callable[..., User]
) -> None:
    user = make_user(email="asker@example.com", scopes=["ask"])
    token = create_access_token(user.id, ["ask"], [])
    r = TestClient(api_app).post(
        "/redact", json={"text": PARAGRAPH}, headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 403
    assert r.json()["error"]["message"] == "Missing scope(s): redact"


def test_placeholder_mode_is_the_default(client: TestClient) -> None:
    r = client.post("/redact", json={"text": PARAGRAPH})
    assert r.status_code == 200
    assert r.json()["redacted_text"] == (
        "Form 16: Smt. <PERSON_1> (PAN <IN_PAN_1>, Aadhaar <IN_AADHAAR_1>), "
        "phone <PHONE_NUMBER_1>, <EMAIL_ADDRESS_1>, A/c No. <BANK_ACCOUNT_1>, IFSC <IN_IFSC_1>. "
        "Vendor GSTIN <IN_GSTIN_1>. TDS u/s 192 on ₹14,00,000."
    )


def test_entities_point_into_the_request_text(client: TestClient) -> None:
    entities = client.post("/redact", json={"text": PARAGRAPH}).json()["entities"]
    assert all(set(e) == {"type", "start", "end", "score"} for e in entities)
    spans = {e["type"]: PARAGRAPH[e["start"] : e["end"]] for e in entities}
    assert spans["IN_PAN"] == PAN and spans["PERSON"] == "Lakshmi Narayanan"
    assert [e["start"] for e in entities] == sorted(e["start"] for e in entities)


@pytest.mark.parametrize("mode", ["placeholder", "mask", "remove"])
def test_no_original_value_is_in_the_response(client: TestClient, mode: str) -> None:
    body = client.post("/redact", json={"text": PARAGRAPH, "mode": mode}).text
    assert [value for value in ORIGINALS if value in body] == []
    assert "14,00,000" in body  # only PII is removed


def test_mask_mode(client: TestClient) -> None:
    r = client.post("/redact", json={"text": f"PAN {PAN}", "mode": "mask"})
    assert r.json()["redacted_text"] == "PAN AAAPZ****C"


def test_text_without_pii(client: TestClient) -> None:
    text = "TDS u/s 194J at 10% on ₹1,50,000"
    r = client.post("/redact", json={"text": text})
    assert r.json() == {"redacted_text": text, "entities": []}


@pytest.mark.parametrize(
    "body",
    [
        {"text": PARAGRAPH, "mode": "rot13"},
        {"text": [PARAGRAPH]},
        {"text": PARAGRAPH + "x" * 100_000},
        {"txt": PARAGRAPH},
        {"text": "ok", "mode": PARAGRAPH},
    ],
)
def test_a_validation_error_does_not_echo_the_text(client: TestClient, body: dict) -> None:
    r = client.post("/redact", json=body, headers={"X-Request-Id": "req-1"})
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "validation_error" and error["request_id"] == "req-1"
    assert [value for value in ORIGINALS if value in r.text] == []


def test_malformed_json_is_not_echoed(client: TestClient) -> None:
    r = client.post(
        "/redact", content=f'{{"text": "{PARAGRAPH}', headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and PAN not in r.text


def test_the_text_is_not_logged(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        client.post("/redact", json={"text": PARAGRAPH})
    assert [value for value in ORIGINALS if value in caplog.text] == []
