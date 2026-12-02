"""POST /auth/token through the real app, on a throwaway SQLite repository."""

from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from taxlens.config import settings
from taxlens.security import auth
from taxlens.security.auth import decode_token
from taxlens.storage.models import User
from tests.conftest import PASSWORD

INVALID = {"code": "invalid_grant", "message": "Incorrect email or password"}


@pytest.fixture
def client(api_app: FastAPI) -> TestClient:
    return TestClient(api_app)


def login(client: TestClient, email: str, password: str = PASSWORD, scope: str = "") -> Response:
    form = {"username": email, "password": password}
    if scope:
        form["scope"] = scope
    return client.post("/auth/token", data=form, headers={"X-Request-Id": "req-1"})


def test_login_returns_a_bearer_token(client: TestClient, make_user: Callable[..., User]) -> None:
    user = make_user(scopes=["ask", "redact"], workspaces=("ws-a", "ws-b"))
    r = login(client, "analyst@example.com")
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == settings.jwt_expire_minutes * 60
    assert body["scope"] == "ask redact"
    claims = decode_token(body["access_token"])
    assert claims["sub"] == user.id
    assert claims["scopes"] == ["ask", "redact"]
    assert claims["ws"] == ["ws-a", "ws-b"]


def test_the_email_is_case_insensitive(client: TestClient, make_user: Callable[..., User]) -> None:
    make_user()
    assert login(client, "  Analyst@Example.COM ").status_code == 200


def test_only_requested_scopes_the_user_has_are_granted(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    make_user(scopes=["ask", "review"])
    body = login(client, "analyst@example.com", scope="ask admin ingest").json()
    assert body["scope"] == "ask"
    assert decode_token(body["access_token"])["scopes"] == ["ask"]


def test_a_wrong_password_is_a_generic_400(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    make_user()
    r = login(client, "analyst@example.com", password="wrong")
    assert r.status_code == 400
    assert r.json() == {"error": {**INVALID, "request_id": "req-1"}}


def test_an_unknown_email_gets_the_same_answer_and_still_hashes(
    client: TestClient, make_user: Callable[..., User], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_user()
    wrong_password = login(client, "analyst@example.com", password="wrong")
    burned: list[bool] = []
    real_burn = auth.burn_password_check
    monkeypatch.setattr(
        "taxlens.api.routes.auth.burn_password_check",
        lambda: burned.append(True) or real_burn(),
    )
    unknown = login(client, "nobody@example.com")
    assert (unknown.status_code, unknown.json()) == (400, wrong_password.json())
    assert burned == [True]  # timing doesn't reveal whether the account exists


def test_an_inactive_user_cannot_log_in(client: TestClient, make_user: Callable[..., User]) -> None:
    make_user(is_active=False)
    r = login(client, "analyst@example.com")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_grant"  # same answer: no account-state oracle


def test_missing_form_fields_are_a_422(client: TestClient) -> None:
    r = client.post("/auth/token", data={"username": "analyst@example.com"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_the_password_is_not_echoed_on_errors(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    make_user()
    r = login(client, "analyst@example.com", password="hunter2-secret")
    assert "hunter2-secret" not in r.text
