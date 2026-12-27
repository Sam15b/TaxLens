"""Warm-up: load what the first request would otherwise wait for (docs/08 § 8.8).

The API scales to zero, so "the first request" happens many times a day. Everything heavy is loaded
lazily, which keeps tests and scripts fast, and with ``WARM_UP=true`` (set in the Docker image) a
background thread loads it as soon as the server starts. The server is up meanwhile: ``/health``
answers, and ``/ready`` waits for the same loads (``load_once``) rather than starting its own.

A step that fails is logged and skipped: the request that needs it will fail with a proper error.
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping

log = logging.getLogger(__name__)


def _dense() -> None:
    from taxlens.llm.embeddings import embed_query

    embed_query("warm-up")


def _sparse() -> None:
    from taxlens.config import settings
    from taxlens.llm.embeddings import embed_bm25, embed_sparse

    if settings.vector_backend == "oracle":
        return  # Oracle Text tokenises in the database: no keyword model to load
    (embed_bm25 if settings.vector_backend == "qdrant" else embed_sparse)(["warm-up"])


def _reranker() -> None:
    from taxlens.config import settings
    from taxlens.retrieval.rerank import get_cross_encoder

    if settings.rerank == "local":
        get_cross_encoder()


def _masker() -> None:
    from taxlens.security.pii import get_masker

    get_masker().mask("warm-up")


def _graph() -> None:
    from taxlens.agent.graph import get_graph

    get_graph()


def _llm_clients() -> None:
    from taxlens.llm.providers import get_chat_model

    get_chat_model()  # builds the clients (their SDKs take a second to import); calls nothing


STEPS: dict[str, Callable[[], object]] = {
    "dense model": _dense,
    "sparse model": _sparse,
    "reranker": _reranker,
    "PII masker": _masker,
    "graph": _graph,
    "LLM clients": _llm_clients,
}


def warm_up(steps: Mapping[str, Callable[[], object]] = STEPS) -> None:
    started = time.monotonic()
    for name, step in steps.items():
        begun = time.monotonic()
        try:
            step()
        except Exception as exc:
            log.warning("warm-up: %s failed: %s: %s", name, type(exc).__name__, exc)
        else:
            log.info("warm-up: %s in %.1fs", name, time.monotonic() - begun)
    log.info("warm-up done in %.1fs", time.monotonic() - started)


def start_warm_up() -> threading.Thread:
    thread = threading.Thread(target=warm_up, name="warm-up", daemon=True)
    thread.start()
    return thread
