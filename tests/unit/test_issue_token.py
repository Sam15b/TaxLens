"""scripts/issue_token.py: the long-lived, narrowly scoped token for CI's smoke test."""

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import issue_token
from taxlens.security.auth import decode_token
from taxlens.storage.models import User
from taxlens.storage.sqlite_repo import SqliteRepository

SERVICE = ["ask", "redact", "review"]


def test_token_has_only_the_scopes_asked_for(
    api_repo: SqliteRepository,
    make_user: Callable[..., User],
    capsys: pytest.CaptureFixture[str],
) -> None:
    user = make_user("smoke@example.com", scopes=SERVICE, workspaces=("ws-a",))
    argv = ["--email", "Smoke@Example.com", "--scope", "ask", "--days", "90"]
    assert issue_token.main(argv, repo=api_repo) == 0
    out, err = capsys.readouterr()
    token = out.strip()
    assert "\n" not in token  # alone on stdout, so it can be piped into `gh secret set`
    claims = decode_token(token)
    assert claims["sub"] == user.id
    assert claims["scopes"] == ["ask"]
    assert claims["ws"] == ["ws-a"]
    issued, expires = (datetime.fromtimestamp(claims[k], UTC) for k in ("iat", "exp"))
    assert expires - issued == timedelta(days=90)
    assert "90-day token" in err and token not in err


def test_the_token_cannot_do_more_than_ask(
    api_app: FastAPI, api_repo: SqliteRepository, make_user: Callable[..., User]
) -> None:
    make_user("smoke@example.com", scopes=SERVICE)
    token = issue_token.issue(api_repo, email="smoke@example.com", scopes=["ask"], days=1)
    response = TestClient(api_app).post(
        "/redact", json={"text": "PAN ABCDE1234F"}, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "insufficient_scope"


@pytest.mark.parametrize(
    ("email", "scopes", "days", "message"),
    [
        ("nobody@example.com", ["ask"], 30, "no user"),
        ("smoke@example.com", ["admin"], 30, "does not hold the scope(s): admin"),
        ("smoke@example.com", ["ask"], 0, "--days must be between"),
        ("smoke@example.com", ["ask"], 401, "--days must be between"),
        ("off@example.com", ["ask"], 30, "deactivated"),
    ],
)
def test_refusals(
    api_repo: SqliteRepository,
    make_user: Callable[..., User],
    email: str,
    scopes: list[str],
    days: int,
    message: str,
) -> None:
    make_user("smoke@example.com", scopes=SERVICE)
    make_user("off@example.com", scopes=SERVICE, is_active=False)
    with pytest.raises(issue_token.TokenError, match=re.escape(message)):
        issue_token.issue(api_repo, email=email, scopes=scopes, days=days)


def test_refuses_the_development_secret(
    api_repo: SqliteRepository,
    make_user: Callable[..., User],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pydantic import SecretStr

    make_user("smoke@example.com", scopes=SERVICE)
    monkeypatch.setattr(issue_token.settings, "jwt_secret", SecretStr("change-me"))
    assert issue_token.main(["--email", "smoke@example.com", "--scope", "ask"], repo=api_repo) == 1
    out, err = capsys.readouterr()
    assert out == "" and "JWT_SECRET" in err
