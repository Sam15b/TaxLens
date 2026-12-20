"""Shared fixtures.

``repo`` is parametrised over Repository backends so the same contract tests run on each one:
SQLite and the Cosmos repository on an in-memory fake run everywhere; ``cosmos`` (the real
emulator: ``docker compose --profile cosmos up -d cosmos``, then ``uv run pytest -m cosmos``) is
skipped when the emulator isn't reachable.

``backend_factory`` does the same for the VectorStore backends (tests/integration/
test_vector_store_contract.py): each one skips when its service or key is missing.
"""

import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from taxlens.api.ratelimit import limiter  # noqa: E402
from taxlens.main import create_app  # noqa: E402
from taxlens.security.auth import create_access_token, hash_password  # noqa: E402
from taxlens.storage.base import Repository  # noqa: E402
from taxlens.storage.cosmos_repo import CosmosRepository  # noqa: E402
from taxlens.storage.models import Membership, Scope, User, Workspace  # noqa: E402
from taxlens.storage.sqlite_repo import SqliteRepository  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeBlobStore,
    FakeCosmosDatabase,
    FakeIngestQueue,
    FakeVectorStore,
)

REPOSITORY_BACKENDS = ["sqlite", "cosmos-fake", pytest.param("cosmos", marks=pytest.mark.cosmos)]
COSMOS_TEST_ENDPOINT = os.environ.get("COSMOS_TEST_ENDPOINT", "http://localhost:8081/")


@pytest.fixture(scope="session")
def cosmos_client() -> Iterator[Any]:
    """A client for the local emulator; skips the test when it isn't running."""
    from azure.cosmos import CosmosClient

    from scripts.init_cosmos import EMULATOR_KEY

    try:
        urllib.request.urlopen(COSMOS_TEST_ENDPOINT, timeout=3)  # noqa: S310 - fixed local URL
    except urllib.error.HTTPError:
        pass  # the emulator answered (e.g. 401 without a signed request)
    except OSError:
        pytest.skip(f"Cosmos DB emulator not reachable at {COSMOS_TEST_ENDPOINT}")
    key = os.environ.get("COSMOS_KEY") or EMULATOR_KEY
    client = CosmosClient(COSMOS_TEST_ENDPOINT, credential=key)
    yield client
    client.close()


@pytest.fixture(params=REPOSITORY_BACKENDS)
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Repository]:
    if request.param == "sqlite":
        sqlite_repo = SqliteRepository(tmp_path / "taxlens.db", migrate=True)
        yield sqlite_repo
        sqlite_repo.dispose()
    elif request.param == "cosmos-fake":
        yield CosmosRepository(FakeCosmosDatabase())  # type: ignore[arg-type]
    else:  # a throwaway database per test on the emulator
        from scripts.init_cosmos import create_containers

        client = request.getfixturevalue("cosmos_client")
        name = f"taxlens-test-{uuid.uuid4().hex[:12]}"
        database = create_containers(client, name)
        try:
            yield CosmosRepository(database)
        finally:
            client.delete_database(name)


@pytest.fixture
def vector_store() -> FakeVectorStore:
    return FakeVectorStore()


# ── Vector-store backends for tests/integration/test_vector_store_contract.py ──
# A param's mark keeps it out of the default run: ``uv run pytest -m integration`` adds Pinecone,
# ``-m qdrant`` a Qdrant server (docker compose --profile qdrant up -d qdrant), ``-m oracle``
# Oracle Database Free (docker compose --profile oracle up -d oracle). ``qdrant-local`` is
# Qdrant's in-process mode: it runs everywhere the client is installed (--extra extensions).
VECTOR_BACKENDS = [
    "qdrant-local",
    pytest.param("qdrant", marks=pytest.mark.qdrant),
    pytest.param("oracle", marks=pytest.mark.oracle),
    pytest.param("pinecone", marks=pytest.mark.integration),
]
QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL", "http://localhost:6333")
# The docker-compose container's app user (CI's oracle job sets its own password).
ORACLE_TEST_DSN = os.environ.get("ORACLE_TEST_DSN", "localhost:1521/FREEPDB1")
ORACLE_TEST_USER = os.environ.get("ORACLE_TEST_USER", "taxlens")


@dataclass
class Backend:
    """A store on throwaway storage. ``settle_seconds``: how long a write may take to show up in
    reads (0 for a store that is consistent at once)."""

    name: str
    store: Any
    settle_seconds: float = 0.0


def _pinecone_backend(cleanups: list[Callable[[], None]]) -> Backend:
    from scripts.cleanup_pinecone import cleanup
    from taxlens.config import settings
    from taxlens.retrieval.pinecone_store import PineconeStore

    if settings.pinecone_api_key is None:
        pytest.skip("PINECONE_API_KEY not set")
    old_prefix = settings.pinecone_namespace_prefix
    prefix = f"test-{uuid.uuid4().hex[:8]}-"
    settings.pinecone_namespace_prefix = prefix
    store = PineconeStore.from_settings()

    def drop() -> None:
        settings.pinecone_namespace_prefix = prefix
        cleanup(store.index, prefix)
        settings.pinecone_namespace_prefix = old_prefix

    cleanups.append(drop)
    return Backend("pinecone", store, settle_seconds=90.0)  # serverless: eventually consistent


def _qdrant_backend(location: str) -> Callable[[list[Callable[[], None]]], Backend]:
    def build(cleanups: list[Callable[[], None]]) -> Backend:
        pytest.importorskip("qdrant_client", reason="uv sync --extra extensions")
        from qdrant_client import QdrantClient

        from taxlens.config import settings
        from taxlens.retrieval.qdrant_store import QdrantStore

        if location != ":memory:":
            try:
                urllib.request.urlopen(f"{location}/readyz", timeout=3)  # noqa: S310 - test URL
            except OSError:
                pytest.skip(f"Qdrant not reachable at {location}")
        client = QdrantClient(location=location)
        collection = f"test-{uuid.uuid4().hex[:12]}"
        store = QdrantStore(client, collection=collection, dim=settings.embedding_dim)
        store.ensure_collection()

        def drop() -> None:
            client.delete_collection(collection)
            client.close()

        cleanups.append(drop)
        return Backend("qdrant", store)  # consistent at once: upserts wait for the write

    return build


def oracle_test_pool() -> Any:
    """A small pool on the test database, or a skip when it isn't reachable."""
    oracledb = pytest.importorskip("oracledb", reason="uv sync --extra extensions")
    from taxlens.config import settings

    password = os.environ.get("ORACLE_TEST_PASSWORD") or settings.oracle_password.get_secret_value()
    try:
        pool = oracledb.create_pool(
            user=ORACLE_TEST_USER, password=password, dsn=ORACLE_TEST_DSN, min=1, max=2
        )
    except oracledb.Error as exc:
        pytest.skip(f"Oracle not reachable at {ORACLE_TEST_DSN}: {exc}")
    return pool


def drop_oracle_table(pool: Any, table: str) -> None:
    """Drop a throwaway table; its vector and Oracle Text indexes go with it."""
    with pool.acquire() as conn, conn.cursor() as cur:
        cur.execute(f"DROP TABLE {table} PURGE")


def _oracle_backend(cleanups: list[Callable[[], None]]) -> Backend:
    from taxlens.config import settings
    from taxlens.retrieval.oracle_store import OracleStore

    pool = oracle_test_pool()
    table = f"test_{uuid.uuid4().hex[:12]}"
    store = OracleStore(pool, table=table, dim=settings.embedding_dim)
    store.ensure_schema()

    def drop() -> None:
        drop_oracle_table(pool, table)
        pool.close()

    cleanups.append(drop)
    return Backend("oracle", store)  # consistent at once: rows and Oracle Text sync on commit


BACKEND_BUILDERS: dict[str, Callable[[list[Callable[[], None]]], Backend]] = {
    "qdrant-local": _qdrant_backend(":memory:"),
    "qdrant": _qdrant_backend(QDRANT_TEST_URL),
    "oracle": _oracle_backend,
    "pinecone": _pinecone_backend,
}


@pytest.fixture(scope="module")
def backend_factory() -> Iterator[Callable[[str], Backend]]:
    """``backend_factory(name)``: that backend, built once per module on throwaway storage, or a
    skip when its service or key is missing. Everything it stored is deleted after the module."""
    built: dict[str, Backend] = {}
    cleanups: list[Callable[[], None]] = []

    def make(name: str) -> Backend:
        if name not in built:
            built[name] = BACKEND_BUILDERS[name](cleanups)
        return built[name]

    yield make
    for drop in reversed(cleanups):
        drop()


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
    limiter.reset()  # the counters are process-wide: don't inherit another test's logins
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
