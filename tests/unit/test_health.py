import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from taxlens.api import deps
from taxlens.api.routes import health as health_routes
from taxlens.api.routes.health import Readiness, get_readiness
from taxlens.main import app, create_app
from taxlens.retrieval.pinecone_store import PineconeStore
from taxlens.storage.blob import AzureBlobStore, UnconfiguredBlobStore
from taxlens.storage.sqlite_repo import SqliteRepository

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_docs_are_served() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "TaxLens"


# ── /ready ──────────────────────────────────────────────────────────────────


def ok() -> None:
    pass


def broken() -> None:
    raise RuntimeError("secret-looking detail: https://cosmos-taxlens-abc.documents.azure.com")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Counting:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def __call__(self) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("down")


def ready(readiness: Readiness) -> Any:
    test_app = create_app()
    test_app.dependency_overrides[get_readiness] = lambda: readiness
    return TestClient(test_app).get("/ready")


def test_ready_when_every_check_passes() -> None:
    response = ready(Readiness({"repository": ok, "vector_store": ok, "blob": ok, "models": ok}))
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"repository": "ok", "vector_store": "ok", "blob": "ok", "models": "ok"},
        "failing": [],
    }


def test_failing_checks_give_503_with_their_names_only(caplog: pytest.LogCaptureFixture) -> None:
    response = ready(Readiness({"repository": ok, "vector_store": broken, "blob": broken}))
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["failing"] == ["vector_store", "blob"]
    assert body["checks"]["repository"] == "ok"
    assert "cosmos-taxlens" not in response.text  # /ready is public: reasons go to the log
    assert "readiness check vector_store failed: RuntimeError" in caplog.text


def test_a_hanging_check_times_out() -> None:
    release = threading.Event()
    try:
        response = ready(Readiness({"models": release.wait, "blob": ok}, timeout=0.2))
        assert response.status_code == 503
        assert response.json()["checks"] == {"models": "timeout", "blob": "ok"}
    finally:
        release.set()


def test_a_pass_is_cached_for_30_seconds() -> None:
    clock, check = Clock(), Counting()
    readiness = Readiness({"repository": check}, clock=clock)
    assert readiness.status() == {"repository": "ok"}
    clock.now = 29.9
    readiness.status()
    assert check.calls == 1
    clock.now = 30.0
    readiness.status()
    assert check.calls == 2


def test_a_failure_is_cached_only_briefly() -> None:
    clock, check = Clock(), Counting(fail=True)
    readiness = Readiness({"repository": check}, clock=clock)
    assert readiness.status() == {"repository": "failed"}
    clock.now = 4.9
    readiness.status()
    assert check.calls == 1
    clock.now = 5.0
    check.fail = False
    assert readiness.status() == {"repository": "ok"}
    assert check.calls == 2


def test_a_check_still_running_is_not_started_again() -> None:
    clock, release, started = Clock(), threading.Event(), []

    def slow_load() -> None:
        started.append(1)
        release.wait()

    readiness = Readiness({"models": slow_load}, timeout=0.1, clock=clock)
    try:
        assert readiness.status() == {"models": "timeout"}
        clock.now = 10.0  # past the failure cache: a new run, but the load is still going
        assert readiness.status() == {"models": "timeout"}
        assert len(started) == 1
        release.set()
        clock.now = 20.0
        assert readiness.status() == {"models": "ok"}
    finally:
        release.set()


# ── the default checks ──────────────────────────────────────────────────────


class FakeIndex:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def describe_index_stats(self) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise ConnectionError("pinecone unreachable")
        return {"total_vector_count": 0}


class FakeContainer:
    def __init__(self, exists: bool) -> None:
        self._exists = exists

    def exists(self) -> bool:
        return self._exists


def test_vector_store_check_pings_pinecone(monkeypatch: pytest.MonkeyPatch) -> None:
    index = FakeIndex()
    monkeypatch.setattr(deps, "get_vector_store", lambda: PineconeStore(index))
    health_routes.check_vector_store()
    assert index.calls == 1
    index.fail = True
    with pytest.raises(ConnectionError):
        health_routes.check_vector_store()


def test_vector_store_check_without_ping_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deps, "get_vector_store", lambda: object())  # an in-process store
    health_routes.check_vector_store()


def test_vector_store_check_fails_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key() -> None:
        raise RuntimeError("PINECONE_API_KEY is not set")

    monkeypatch.setattr(deps, "get_vector_store", no_key)
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        health_routes.check_vector_store()


@pytest.mark.parametrize(
    ("store", "message"),
    [
        (AzureBlobStore(FakeContainer(exists=False)), "does not exist"),
        (UnconfiguredBlobStore(), "not configured"),
    ],
)
def test_blob_check_fails(monkeypatch: pytest.MonkeyPatch, store: object, message: str) -> None:
    monkeypatch.setattr(deps, "get_blob_store", lambda: store)
    with pytest.raises(RuntimeError, match=message):
        health_routes.check_blob()


def test_blob_check_passes_when_the_container_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deps, "get_blob_store", lambda: AzureBlobStore(FakeContainer(True)))
    health_routes.check_blob()


def test_repository_check(
    monkeypatch: pytest.MonkeyPatch, api_repo: SqliteRepository, tmp_path: Path
) -> None:
    monkeypatch.setattr(deps, "get_repository", lambda: api_repo)
    health_routes.check_repository()  # works, though the public workspace doesn't exist yet

    unmigrated = SqliteRepository(tmp_path / "empty.db")
    monkeypatch.setattr(deps, "get_repository", lambda: unmigrated)
    try:
        with pytest.raises(Exception, match="no such table"):
            health_routes.check_repository()
    finally:
        unmigrated.dispose()


def test_models_check_loads_both_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from taxlens.llm import embeddings

    loaded: list[str] = []
    monkeypatch.setattr(embeddings, "get_embedder", lambda: loaded.append("dense"))
    monkeypatch.setattr(embeddings, "get_sparse_embedder", lambda: loaded.append("sparse"))
    monkeypatch.setattr(embeddings, "get_bm25_embedder", lambda: loaded.append("bm25"))
    health_routes.check_models()
    assert loaded == ["dense", "sparse"]


def test_models_check_loads_bm25_instead_for_qdrant(monkeypatch: pytest.MonkeyPatch) -> None:
    from taxlens.config import settings
    from taxlens.llm import embeddings

    loaded: list[str] = []
    monkeypatch.setattr(settings, "vector_backend", "qdrant")
    monkeypatch.setattr(embeddings, "get_embedder", lambda: loaded.append("dense"))
    monkeypatch.setattr(embeddings, "get_sparse_embedder", lambda: loaded.append("sparse"))
    monkeypatch.setattr(embeddings, "get_bm25_embedder", lambda: loaded.append("bm25"))
    health_routes.check_models()
    assert loaded == ["dense", "bm25"]
