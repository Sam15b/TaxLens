"""The auth, scope and workspace dependencies (taxlens/api/deps.py) on a tiny app."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated

import pytest
from fastapi import FastAPI, Security
from fastapi.testclient import TestClient

from taxlens.api import deps
from taxlens.api.deps import CurrentUser, get_current_user, get_optional_workspace, get_workspace
from taxlens.api.errors import install_error_handlers
from taxlens.security.auth import create_access_token
from taxlens.storage.models import User
from taxlens.storage.sqlite_repo import SqliteRepository


@pytest.fixture
def client(api_repo: SqliteRepository) -> TestClient:
    app = FastAPI()
    install_error_handlers(app)
    app.dependency_overrides[deps.get_repository] = lambda: api_repo

    @app.get("/me")
    def me(user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])]) -> dict:
        return {"id": user.id, "scopes": sorted(user.scopes), "jti": user.token_id}

    @app.get("/ws")
    def ws(
        user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])],
        workspace_id: Annotated[str, Security(get_workspace, scopes=["ask"])],
    ) -> dict:
        return {"workspace_id": workspace_id}

    @app.get("/maybe-ws")
    def maybe_ws(
        workspace_id: Annotated[str | None, Security(get_optional_workspace, scopes=["ask"])],
    ) -> dict:
        return {"workspace_id": workspace_id}

    return TestClient(app)


def bearer(user: User, scopes: list[str] | None = None, ws: list[str] | None = None) -> dict:
    token = create_access_token(user.id, user.scopes if scopes is None else scopes, ws or [])
    return {"Authorization": f"Bearer {token}"}


def test_a_valid_token_reaches_the_route(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(scopes=["ask", "redact"])
    r = client.get("/me", headers=bearer(user))
    assert r.status_code == 200
    assert r.json()["id"] == user.id and r.json()["scopes"] == ["ask", "redact"]


def test_no_token_is_a_401_with_a_bearer_challenge(client: TestClient) -> None:
    r = client.get("/me")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert r.headers["WWW-Authenticate"] == 'Bearer scope="ask"'


@pytest.mark.parametrize(
    "authorization", ["Bearer not-a-jwt", "Basic dXNlcjpwYXNz", "Bearer ", "eyJhbGciOi"]
)
def test_a_bad_authorization_header_is_a_401(client: TestClient, authorization: str) -> None:
    r = client.get("/me", headers={"Authorization": authorization})
    assert r.status_code == 401


def test_an_expired_token_is_a_401(client: TestClient, make_user: Callable[..., User]) -> None:
    user = make_user()
    old = create_access_token(user.id, ["ask"], [], now=datetime.now(UTC) - timedelta(hours=3))
    r = client.get("/me", headers={"Authorization": f"Bearer {old}"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_token"


def test_a_deleted_or_unknown_user_is_a_401(client: TestClient) -> None:
    ghost = User(email="ghost@example.com", password_hash="x", scopes=["ask"])  # never saved
    assert client.get("/me", headers=bearer(ghost)).status_code == 401


def test_a_deactivated_user_is_a_401_before_the_token_expires(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(is_active=False)
    assert client.get("/me", headers=bearer(user)).status_code == 401


def test_a_missing_scope_is_a_403(client: TestClient, make_user: Callable[..., User]) -> None:
    user = make_user(scopes=["ask", "redact"])
    r = client.get("/me", headers=bearer(user, scopes=["redact"]))
    assert r.status_code == 403
    assert r.json()["error"] == {
        "code": "insufficient_scope",
        "message": "Missing scope(s): ask",
        "request_id": None,
    }


def test_token_scopes_the_user_no_longer_has_are_ignored(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(scopes=["redact"])  # e.g. "ask" was taken away after login
    assert client.get("/me", headers=bearer(user, scopes=["ask", "redact"])).status_code == 403


def test_a_member_gets_their_workspace(client: TestClient, make_user: Callable[..., User]) -> None:
    user = make_user(workspaces=("ws-a",))
    r = client.get("/ws", headers={**bearer(user, ws=["ws-a"]), "X-Workspace-Id": "ws-a"})
    assert r.status_code == 200 and r.json() == {"workspace_id": "ws-a"}


def test_a_workspace_not_in_the_token_is_a_403(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(workspaces=("ws-a",))  # member in the repository, but not in the token
    r = client.get("/ws", headers={**bearer(user, ws=[]), "X-Workspace-Id": "ws-a"})
    assert r.status_code == 403 and r.json()["error"]["message"] == deps.NOT_A_MEMBER


def test_a_removed_membership_is_a_403_with_an_unexpired_token(
    client: TestClient, make_user: Callable[..., User], api_repo: SqliteRepository
) -> None:
    user = make_user(workspaces=("ws-a",))
    headers = {**bearer(user, ws=["ws-a"]), "X-Workspace-Id": "ws-a"}
    assert client.get("/ws", headers=headers).status_code == 200
    assert api_repo.remove_member(user.id, "ws-a")
    r = client.get("/ws", headers=headers)
    assert r.status_code == 403 and r.json()["error"]["message"] == deps.NOT_A_MEMBER


def test_another_users_workspace_is_a_403(
    client: TestClient, make_user: Callable[..., User], api_repo: SqliteRepository
) -> None:
    make_user(email="a@example.com", workspaces=("ws-a",))
    b = make_user(email="b@example.com", workspaces=("ws-b",))
    r = client.get("/ws", headers={**bearer(b, ws=["ws-b"]), "X-Workspace-Id": "ws-a"})
    assert r.status_code == 403


def test_the_workspace_header_is_required(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user()
    assert client.get("/ws", headers=bearer(user)).status_code == 422


def test_scope_is_checked_before_the_workspace(
    client: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(scopes=["redact"], workspaces=("ws-a",))
    r = client.get("/ws", headers={**bearer(user, ws=["ws-a"]), "X-Workspace-Id": "ws-a"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "insufficient_scope"


def test_the_optional_workspace(client: TestClient, make_user: Callable[..., User]) -> None:
    user = make_user(workspaces=("ws-a",))
    headers = bearer(user, ws=["ws-a"])
    assert client.get("/maybe-ws", headers=headers).json() == {"workspace_id": None}
    with_ws = client.get("/maybe-ws", headers={**headers, "X-Workspace-Id": "ws-a"})
    assert with_ws.json() == {"workspace_id": "ws-a"}
    other = client.get("/maybe-ws", headers={**headers, "X-Workspace-Id": "ws-z"})
    assert other.status_code == 403


def test_the_user_is_loaded_once_per_request(
    client: TestClient,
    make_user: Callable[..., User],
    api_repo: SqliteRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = make_user(workspaces=("ws-a",))
    calls: list[str] = []
    real_get_user = api_repo.get_user
    monkeypatch.setattr(api_repo, "get_user", lambda uid: calls.append(uid) or real_get_user(uid))
    client.get("/ws", headers={**bearer(user, ws=["ws-a"]), "X-Workspace-Id": "ws-a"})
    assert calls == [user.id]
