"""Shared fixtures.

``repo`` is parametrised over Repository backends so the same contract tests run on each one.
SQLite runs everywhere; the Cosmos DB backend joins the list once it exists.
"""

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI

# Tests run untraced, even with a PHOENIX_COLLECTOR_ENDPOINT in .env (set before settings load).
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = ""
# A 32+ byte signing key, so PyJWT doesn't warn and no developer secret is used.
os.environ["JWT_SECRET"] = "test-only-jwt-secret-0123456789abcdef"

from taxlens.api.deps import (  # noqa: E402
    get_blob_store,
    get_ingest_queue,
    get_repository,
    get_vector_store,
)
from taxlens.main import create_app  # noqa: E402
from taxlens.security.auth import create_access_token, hash_password  # noqa: E402
from taxlens.storage.base import Repository  # noqa: E402
from taxlens.storage.models import Membership, Scope, User, Workspace  # noqa: E402
from taxlens.storage.sqlite_repo import SqliteRepository  # noqa: E402
from tests.fakes import FakeBlobStore, FakeIngestQueue, FakeVectorStore  # noqa: E402

REPOSITORY_BACKENDS = ["sqlite"]


@pytest.fixture(params=REPOSITORY_BACKENDS)
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Repository]:
    if request.param == "sqlite":
        sqlite_repo = SqliteRepository(tmp_path / "taxlens.db", migrate=True)
        yield sqlite_repo
        sqlite_repo.dispose()
    else:  # pragma: no cover - future backends
        pytest.skip(f"backend {request.param} not available")


@pytest.fixture
def vector_store() -> FakeVectorStore:
    return FakeVectorStore()


# ── API fixtures: a real app on a throwaway SQLite repository ─────────
PASSWORD = "correct horse battery staple"
ALL_SCOPES: list[Scope] = ["ask", "review", "ingest", "redact", "admin"]


@pytest.fixture(scope="session")
def password_hash() -> str:
    return hash_password(PASSWORD)  # argon2 is slow on purpose: hash once per session


@pytest.fixture
def api_repo(tmp_path: Path) -> Iterator[SqliteRepository]:
    sqlite_repo = SqliteRepository(tmp_path / "api.db", migrate=True)
    yield sqlite_repo
    sqlite_repo.dispose()


@pytest.fixture
def make_user(api_repo: SqliteRepository, password_hash: str) -> Callable[..., User]:
    """Create a user (password ``PASSWORD``) and make them a member of ``workspaces``."""

    def make(
        email: str = "analyst@example.com",
        scopes: list[Scope] | None = None,
        workspaces: tuple[str, ...] = (),
        is_active: bool = True,
    ) -> User:
        user = User(
            email=email,
            password_hash=password_hash,
            scopes=ALL_SCOPES if scopes is None else scopes,
            is_active=is_active,
        )
        api_repo.create_user(user)
        for workspace_id in workspaces:
            if api_repo.get_workspace(workspace_id) is None:
                api_repo.create_workspace(Workspace(id=workspace_id, name=workspace_id))
            api_repo.add_member(Membership(user_id=user.id, workspace_id=workspace_id))
        return user

    return make


@pytest.fixture
def api_store() -> FakeVectorStore:
    """The vector store behind the API's document routes (``/ask`` is wired with ``wire_qa``)."""
    return FakeVectorStore()


@pytest.fixture
def api_blobs() -> FakeBlobStore:
    return FakeBlobStore()


@pytest.fixture
def api_queue() -> FakeIngestQueue:
    return FakeIngestQueue()


@pytest.fixture
def api_app(
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
    api_queue: FakeIngestQueue,
) -> FastAPI:
    app = create_app()
    app.dependency_overrides[get_repository] = lambda: api_repo
    app.dependency_overrides[get_vector_store] = lambda: api_store
    app.dependency_overrides[get_blob_store] = lambda: api_blobs
    app.dependency_overrides[get_ingest_queue] = lambda: api_queue
    return app


@pytest.fixture
def api_user(make_user: Callable[..., User]) -> User:
    """An analyst with every scope except ``admin``, member of workspace ``ws-a``."""
    return make_user(scopes=["ask", "review", "ingest", "redact"], workspaces=("ws-a",))


@pytest.fixture
def auth_headers(api_user: User) -> dict[str, str]:
    token = create_access_token(api_user.id, api_user.scopes, ["ws-a"])
    return {"Authorization": f"Bearer {token}"}
