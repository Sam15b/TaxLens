"""Rate limits on /auth/token, /ask and /review (taxlens/api/ratelimit.py)."""

from collections.abc import Callable

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from httpx import Response

from taxlens.agent.graph import get_graph
from taxlens.api.ratelimit import client_ip
from taxlens.config import settings
from taxlens.security.auth import create_access_token
from taxlens.storage.models import User
from taxlens.storage.sqlite_repo import SqliteRepository
from tests.conftest import PASSWORD
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa

WS_A = {"X-Workspace-Id": "ws-a"}


def login(client: TestClient, password: str = "", **headers: str) -> Response:
    form = {"username": "analyst@example.com", "password": password or "wrong"}
    return client.post("/auth/token", data=form, headers=headers)


def review(client: TestClient) -> int:
    """A cheap call that gets past auth: the document doesn't exist."""
    return client.post("/review", json={"document_id": "missing"}, headers=WS_A).status_code


def signed_in(app: FastAPI, user: User) -> TestClient:
    token = create_access_token(user.id, user.scopes, ["ws-a"])
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def test_the_sixth_login_in_a_minute_is_a_429(
    api_app: FastAPI, make_user: Callable[..., User]
) -> None:
    make_user()
    client = TestClient(api_app)
    assert [login(client).status_code for _ in range(5)] == [400] * 5

    r = login(client, PASSWORD, **{"X-Request-Id": "req-6"})  # even with the right password

    assert r.status_code == 429
    error = r.json()["error"]
    assert (error["code"], error["request_id"]) == ("rate_limited", "req-6")
    assert 1 <= int(r.headers["Retry-After"]) <= 60


def test_a_throttled_login_costs_no_hash_and_no_audit_row(
    api_app: FastAPI,
    api_repo: SqliteRepository,
    make_user: Callable[..., User],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_user()
    client = TestClient(api_app)
    for _ in range(5):
        login(client)
    monkeypatch.setattr(
        "taxlens.api.routes.auth.verify_password", lambda *_: pytest.fail("hashed anyway")
    )
    assert login(client).status_code == 429
    assert len(api_repo.list_audit("_system")) == 5


def test_successful_logins_count_too(api_app: FastAPI, make_user: Callable[..., User]) -> None:
    make_user()
    client = TestClient(api_app)
    assert [login(client, PASSWORD).status_code for _ in range(6)] == [200] * 5 + [429]


def test_logins_are_counted_per_client_behind_a_proxy(
    api_app: FastAPI, make_user: Callable[..., User], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "trusted_proxy_hops", 1)
    make_user()
    client = TestClient(api_app)
    # The caller forges a new left-hand entry each time; the proxy's own entry is what counts.
    codes = [
        login(client, **{"X-Forwarded-For": f"10.0.0.{n}, 203.0.113.7"}).status_code
        for n in range(6)
    ]
    assert codes == [400] * 5 + [429]
    assert login(client, **{"X-Forwarded-For": "203.0.113.8"}).status_code == 400


def test_x_forwarded_for_is_ignored_without_a_trusted_proxy(
    api_app: FastAPI, make_user: Callable[..., User]
) -> None:
    make_user()
    client = TestClient(api_app)
    codes = [login(client, **{"X-Forwarded-For": f"203.0.113.{n}"}).status_code for n in range(6)]
    assert codes[-1] == 429


def test_review_is_limited_per_user(
    api_app: FastAPI, api_user: User, make_user: Callable[..., User]
) -> None:
    colleague = make_user(email="b@example.com", workspaces=("ws-a",))
    client = signed_in(api_app, api_user)
    assert [review(client) for _ in range(11)] == [404] * 10 + [429]
    assert review(signed_in(api_app, colleague)) == 404  # same address, another user


def test_ask_is_limited_on_its_own_count(
    api_app: FastAPI, api_user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "rate_limit_ask", 2)
    get_graph.cache_clear()
    store = FakeVectorStore()
    store.upsert(corpus_chunks())
    wire_qa(monkeypatch, store, ScriptedChatModel(*["TDS is 10% [S1]."] * 3))
    client = signed_in(api_app, api_user)

    codes = [
        client.post("/ask", json={"question": "TDS rate on fees?"}).status_code for _ in range(3)
    ]

    assert codes == [200, 200, 429]
    assert review(client) == 404


def test_refused_requests_do_not_count(api_app: FastAPI, api_user: User) -> None:
    client = signed_in(api_app, api_user)
    for _ in range(11):
        assert client.post("/review", json={}, headers=WS_A).status_code == 422
    assert review(client) == 404


def test_only_the_expensive_routes_declare_a_429(api_app: FastAPI) -> None:
    paths = api_app.openapi()["paths"]
    limited = {p for p, ops in paths.items() if any("429" in o["responses"] for o in ops.values())}
    assert limited == {"/ask", "/review", "/auth/token"}


@pytest.mark.parametrize(
    ("peer", "hops", "forwarded", "expected"),
    [
        ("198.51.100.1", 0, "203.0.113.7", "198.51.100.1"),
        ("10.0.0.1", 1, "1.1.1.1, 203.0.113.7", "203.0.113.7"),
        ("10.0.0.1", 2, "1.1.1.1, 203.0.113.7, 10.0.0.2", "203.0.113.7"),
        ("10.0.0.1", 2, "203.0.113.7", "10.0.0.1"),  # fewer entries than proxies: don't guess
        ("10.0.0.1", 1, None, "10.0.0.1"),
        ("2001:db8:1:2:aaaa::1", 0, None, "2001:db8:1:2::/64"),
        ("2001:db8:1:2:bbbb::9", 0, None, "2001:db8:1:2::/64"),
        ("::ffff:203.0.113.7", 0, None, "203.0.113.7"),
    ],
)
def test_client_ip(
    monkeypatch: pytest.MonkeyPatch, peer: str, hops: int, forwarded: str | None, expected: str
) -> None:
    monkeypatch.setattr(settings, "trusted_proxy_hops", hops)
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    scope = {"type": "http", "headers": headers, "client": (peer, 1234)}
    assert client_ip(Request(scope)) == expected
