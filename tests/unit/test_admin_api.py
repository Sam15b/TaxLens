"""GET /admin/audit: admin scope only, one workspace per call, newest first."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.security.audit import SYSTEM_WORKSPACE_ID
from taxlens.security.auth import create_access_token
from taxlens.storage.models import AuditEvent, User
from taxlens.storage.sqlite_repo import SqliteRepository
from tests.conftest import PASSWORD

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)  # before any row a test writes now


@pytest.fixture
def admin(make_user: Callable[..., User]) -> User:
    return make_user(email="admin@example.com", workspaces=("ws-a",))  # every scope


@pytest.fixture
def as_admin(api_app: FastAPI, admin: User) -> TestClient:
    token = create_access_token(admin.id, admin.scopes, ["ws-a"])
    return TestClient(api_app, headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def seeded(api_repo: SqliteRepository) -> SqliteRepository:
    for minute, ws in enumerate(["ws-a", "ws-b", "ws-a", "ws-a"]):
        api_repo.append_audit(
            AuditEvent(workspace_id=ws, action="ask", at=T0 + timedelta(minutes=minute))
        )
    return api_repo


def test_an_admin_lists_one_workspace_newest_first(
    as_admin: TestClient, seeded: SqliteRepository
) -> None:
    r = as_admin.get("/admin/audit", params={"workspace_id": "ws-a"})
    assert r.status_code == 200
    body = r.json()
    assert body["workspace_id"] == "ws-a"
    times = [e["at"] for e in body["events"]]
    assert len(times) == 3 and times == sorted(times, reverse=True)
    assert {e["workspace_id"] for e in body["events"]} == {"ws-a"}
    assert "schema_version" not in body["events"][0]


def test_limit_is_respected_and_bounded(as_admin: TestClient, seeded: SqliteRepository) -> None:
    r = as_admin.get("/admin/audit", params={"workspace_id": "ws-a", "limit": 2})
    assert len(r.json()["events"]) == 2
    for bad in (0, 501):
        r = as_admin.get("/admin/audit", params={"workspace_id": "ws-a", "limit": bad})
        assert r.status_code == 422


def test_the_workspace_is_required(as_admin: TestClient) -> None:
    r = as_admin.get("/admin/audit")
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_system_holds_the_logins(api_app: FastAPI, as_admin: TestClient, api_user: User) -> None:
    anonymous = TestClient(api_app)
    anonymous.post("/auth/token", data={"username": api_user.email, "password": PASSWORD})
    anonymous.post("/auth/token", data={"username": api_user.email, "password": "nope"})
    events = as_admin.get("/admin/audit", params={"workspace_id": SYSTEM_WORKSPACE_ID}).json()[
        "events"
    ]
    assert [(e["action"], e["user_id"]) for e in events] == [
        ("login_failed", api_user.id),
        ("login", api_user.id),
    ]


def test_a_non_admin_gets_403_and_the_attempt_is_recorded(
    api_app: FastAPI,
    auth_headers: dict[str, str],
    api_user: User,
    seeded: SqliteRepository,
) -> None:
    r = TestClient(api_app, headers=auth_headers).get(
        "/admin/audit", params={"workspace_id": "ws-a"}
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "insufficient_scope"
    [attempt] = [e for e in seeded.list_audit(SYSTEM_WORKSPACE_ID) if e.action == "read_audit"]
    assert (attempt.user_id, attempt.outcome) == (api_user.id, "refused")


def test_reading_is_audited_in_the_workspace_that_was_read(
    as_admin: TestClient, admin: User, seeded: SqliteRepository
) -> None:
    as_admin.get("/admin/audit", params={"workspace_id": "ws-a"})
    latest = seeded.list_audit("ws-a", limit=1)[0]
    assert (latest.action, latest.user_id, latest.outcome) == ("read_audit", admin.id, "ok")
    # A workspace that doesn't exist (any more) is read, but the row goes to _system.
    assert as_admin.get("/admin/audit", params={"workspace_id": "ws-b"}).status_code == 200
    assert seeded.list_audit("ws-b", limit=1)[0].action == "ask"
    assert seeded.list_audit(SYSTEM_WORKSPACE_ID, limit=1)[0].action == "read_audit"
