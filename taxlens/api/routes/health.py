"""Liveness and readiness probes (docs/05-api-reference.md § 5.7).

``/health`` says the process is alive. ``/ready`` says it can serve: every check below passes.

- ``repository``: a point read in SQLite / Cosmos DB (an unmigrated SQLite file fails it too)
- ``vector_store``: Pinecone ``describe_index_stats`` (an in-process store has nothing to ping)
- ``blob``: the documents container exists
- ``models``: the dense and sparse embedding models and the PII masker are loaded. The warm-up
  (``taxlens/warmup.py``) loads them at startup and this waits for it; without it, the first
  ``/ready`` loads them, so a smoke test that waits for it also warms up a new revision

The checks run in parallel, each given ``CHECK_TIMEOUT`` seconds, and a check that is still running
from an earlier probe is waited for rather than started again (two model loads would double the
memory). A pass is cached for ``CACHE_SECONDS`` so probes never hammer Pinecone or Cosmos DB, and a
failure for ``FAILURE_CACHE_SECONDS``, so a recovered dependency is seen soon. ``/ready`` needs no
token, so a 503 names only the failing checks; the reasons go to the log.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel

from taxlens.storage.blob import NOT_CONFIGURED
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

log = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

CHECK_TIMEOUT = 15.0
CACHE_SECONDS = 30.0
FAILURE_CACHE_SECONDS = 5.0

Check = Callable[[], object]
"""A readiness check: passes unless it raises."""
CheckStatus = Literal["ok", "failed", "timeout"]


# ── the checks ──────────────────────────────────────────────────────────────


def check_repository() -> None:
    from taxlens.api.deps import get_repository

    get_repository().get_workspace(PUBLIC_WORKSPACE_ID)  # missing is fine: the call must work


def check_vector_store() -> None:
    from taxlens.api.deps import get_vector_store

    ping = getattr(get_vector_store(), "ping", None)
    if ping is not None:
        ping()


def check_blob() -> None:
    from taxlens.api.deps import get_blob_store

    exists = getattr(get_blob_store(), "container_exists", None)
    if exists is None:
        raise RuntimeError(NOT_CONFIGURED)
    if not exists():
        raise RuntimeError("the documents container does not exist")


def check_models() -> None:
    from taxlens.llm.embeddings import get_embedder, get_keyword_embedder
    from taxlens.security.pii import get_masker

    get_embedder()
    get_keyword_embedder()  # SPLADE, BM25 with VECTOR_BACKEND=qdrant, none for oracle
    get_masker()  # every /ask and /redact needs it


DEFAULT_CHECKS: dict[str, Check] = {
    "repository": check_repository,
    "vector_store": check_vector_store,
    "blob": check_blob,
    "models": check_models,
}


# ── running them ────────────────────────────────────────────────────────────


class Readiness:
    """Runs the checks, at most one run at a time, and caches the outcome."""

    def __init__(
        self,
        checks: Mapping[str, Check],
        *,
        timeout: float = CHECK_TIMEOUT,
        ttl: float = CACHE_SECONDS,
        failure_ttl: float = FAILURE_CACHE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.checks = dict(checks)
        self.timeout = timeout
        self.ttl = ttl
        self.failure_ttl = failure_ttl
        self.clock = clock
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, len(self.checks)), thread_name_prefix="readiness"
        )
        self._running: dict[str, Future[object]] = {}
        self._lock = threading.Lock()
        self._result: dict[str, CheckStatus] | None = None
        self._expires = 0.0

    def status(self) -> dict[str, CheckStatus]:
        with self._lock:
            if self._result is None or self.clock() >= self._expires:
                self._result = self._run()
                ok = all(s == "ok" for s in self._result.values())
                self._expires = self.clock() + (self.ttl if ok else self.failure_ttl)
            return dict(self._result)

    def _run(self) -> dict[str, CheckStatus]:
        for name, check in self.checks.items():
            running = self._running.get(name)
            if running is None or running.done():
                self._running[name] = self._executor.submit(check)
        futures = {name: self._running[name] for name in self.checks}
        wait(futures.values(), timeout=self.timeout)

        result: dict[str, CheckStatus] = {}
        for name, future in futures.items():
            if not future.done():
                log.warning("readiness check %s still running after %.0f s", name, self.timeout)
                result[name] = "timeout"
            elif (exc := future.exception()) is not None:
                log.warning("readiness check %s failed: %s: %s", name, type(exc).__name__, exc)
                result[name] = "failed"
            else:
                result[name] = "ok"
        return result


_readiness: Readiness | None = None
_readiness_lock = threading.Lock()


def get_readiness() -> Readiness:
    """The process-wide readiness (one cache). Tests swap it with ``app.dependency_overrides``."""
    global _readiness
    with _readiness_lock:
        if _readiness is None:
            _readiness = Readiness(DEFAULT_CHECKS)
        return _readiness


# ── routes ──────────────────────────────────────────────────────────────────


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, CheckStatus]
    failing: list[str]


@router.get("/health")
def health() -> dict[str, str]:
    """The process is alive (liveness probe)."""
    return {"status": "ok"}


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse, "description": "A check failed or timed out"}},
)
def ready(
    response: Response, readiness: Annotated[Readiness, Depends(get_readiness)]
) -> ReadyResponse:
    """The repository, vector store, blob container and embedding models all work (readiness
    probe). 503 lists the checks that failed."""
    checks = readiness.status()
    failing = [name for name, status in checks.items() if status != "ok"]
    if failing:
        response.status_code = 503
    return ReadyResponse(status="not_ready" if failing else "ready", checks=checks, failing=failing)
