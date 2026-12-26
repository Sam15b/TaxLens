"""POST /calculate: the tax calculator over HTTP, with no LLM."""

from collections.abc import Callable
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.agent.nodes import calc
from taxlens.security.audit import SYSTEM_WORKSPACE_ID
from taxlens.security.auth import create_access_token
from taxlens.storage.models import User
from taxlens.storage.sqlite_repo import SqliteRepository
from taxlens.storage.tables import audit_log


@pytest.fixture
def client(api_app: FastAPI, auth_headers: dict[str, str]) -> TestClient:
    return TestClient(api_app, headers=auth_headers)


def test_salary_14_lakh_without_an_llm(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_llm() -> None:
        raise AssertionError("the LLM must not be used")

    monkeypatch.setattr(calc, "get_extractor", no_llm)
    r = client.post("/calculate", json={"gross_income": 1_400_000})
    assert r.status_code == 200
    body = r.json()
    assert (body["tax_year"], body["regime"]) == ("2025-26", "new")
    assert (body["taxable_income"], body["cess"], body["total_tax"]) == (1_325_000, 3_150, 81_900)
    assert body["breakdown"][-1] == {
        "lower": 1_200_000,
        "upper": 1_325_000,
        "rate": 0.15,
        "tax": 18_750,
    }
    assert "Finance Act, 2025" in body["basis"] and "Surcharge" in body["basis"]
    assert body["disclaimer"]


def test_old_regime_caps_deductions(client: TestClient) -> None:
    body = {"gross_income": 1_000_000, "regime": "old", "deductions": {"80C": 200_000}}
    assert client.post("/calculate", json=body).json()["deductions"] == 150_000


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"gross_income": -1},
        {"gross_income": "1e400"},  # would overflow the calculator's Decimal context
        {"gross_income": "NaN"},
        {"gross_income": 900_000, "regime": "flat"},
        {"gross_income": 900_000, "tax_year": "../x"},
        {"gross_income": 900_000, "regime": "old", "deductions": {"80G": "1e400"}},
    ],
)
def test_bad_input_is_a_422(client: TestClient, body: dict[str, Any]) -> None:
    r = client.post("/calculate", json=body)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_the_largest_amount_is_computed(client: TestClient) -> None:
    assert client.post("/calculate", json={"gross_income": 10**12}).status_code == 200


def test_a_year_without_rules_names_the_supported_ones(client: TestClient) -> None:
    r = client.post("/calculate", json={"gross_income": 900_000, "tax_year": "2019-20"})
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "unsupported_tax_year" and "2025-26" in error["message"]


def test_it_needs_the_ask_scope(api_app: FastAPI, make_user: Callable[..., User]) -> None:
    user = make_user(email="masker@example.com", scopes=["redact"])
    token = create_access_token(user.id, ["redact"], [])
    r = TestClient(api_app).post(
        "/calculate",
        json={"gross_income": 900_000},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "insufficient_scope"


def test_the_audit_row_holds_no_amounts(
    client: TestClient, api_repo: SqliteRepository, api_user: User
) -> None:
    client.post("/calculate", json={"gross_income": 1_234_567})
    with api_repo.engine.connect() as conn:
        [row] = conn.execute(sa.select(audit_log)).mappings().all()
    assert (row["action"], row["workspace_id"], row["user_id"], row["outcome"], row["route"]) == (
        "calculate",
        SYSTEM_WORKSPACE_ID,
        api_user.id,
        "ok",
        "calc",
    )
    assert row["request_hash"] is None and "1234567" not in str(dict(row))
