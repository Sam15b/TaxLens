"""Optional reranking (``RERANK``, experiment E8): a cross-encoder reads the question together with
each candidate chunk, which is slower but sharper than comparing vectors computed separately.

- ``none`` (default): the store's own order.
- ``local``: a FastEmbed cross-encoder on the CPU (``RERANK_LOCAL_MODEL``). Free, nothing leaves
  the machine, but it takes about 3 s per question on one core.
- ``pinecone``: Pinecone Inference (``RERANK_PINECONE_MODEL``), a network call. The Starter plan
  allows 500 requests a month, and the question (already masked) and the chunks go to Pinecone.

Reranking is an extra, so it never fails a question: when it errors (quota, network, a model that
can't be downloaded), the store's order is used and a warning logged.
"""

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

from taxlens.config import settings
from taxlens.retrieval.base import SearchHit

log = logging.getLogger(__name__)

LOCAL_BATCH = 4  # question + chunk pairs of up to 512 tokens: memory grows with the batch

Reranker = Callable[[str, Sequence[str]], list[float]]
"""``(question, texts)`` → one relevance score per text, in order; higher is better."""

_load = threading.Lock()


@lru_cache(maxsize=1)
def _cross_encoder(model: str) -> Any:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(
        model, cache_dir=settings.fastembed_cache_path, threads=settings.embedding_threads
    )


def get_cross_encoder() -> Any:
    """The local model, loaded once (downloaded to ``FASTEMBED_CACHE_PATH`` on first use)."""
    with _load:  # as load_once, but following a changed model name
        return _cross_encoder(settings.rerank_local_model)


def local_scores(question: str, texts: Sequence[str]) -> list[float]:
    model = get_cross_encoder()
    return [float(s) for s in model.rerank(question, list(texts), batch_size=LOCAL_BATCH)]


@lru_cache(maxsize=1)
def _pinecone_inference() -> Any:
    from pinecone import Pinecone

    if settings.pinecone_api_key is None:
        raise RuntimeError("PINECONE_API_KEY is not set (add it to .env)")
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value()).inference


def pinecone_scores(question: str, texts: Sequence[str]) -> list[float]:
    result = _pinecone_inference().rerank(
        model=settings.rerank_pinecone_model,
        query=question,
        documents=list(texts),
        return_documents=False,
        parameters={"truncate": "END"},  # the default refuses a pair over the model's limit
    )
    scores = {r.index: float(r.score) for r in result.data}
    return [scores[i] for i in range(len(texts))]


def get_reranker() -> Reranker | None:
    match settings.rerank:
        case "local":
            return local_scores
        case "pinecone":
            return pinecone_scores
    return None


def rerank(question: str, hits: Sequence[SearchHit], k: int, reranker: Reranker) -> list[SearchHit]:
    """The ``k`` best hits by the reranker's score, which replaces the store's. Ties keep the
    store's order."""
    if not hits:
        return []
    try:
        scores = reranker(question, [h.content for h in hits])
        rescored = [replace(h, score=s) for h, s in zip(hits, scores, strict=True)]
    except Exception as exc:  # the text could quote the question: the type is enough
        log.warning("reranking failed, using the search order: %s", type(exc).__name__)
        return list(hits[:k])
    return sorted(rescored, key=lambda h: -h.score)[:k]
