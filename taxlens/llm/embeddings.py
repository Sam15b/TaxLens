"""Local dense embeddings with FastEmbed (ONNX on the CPU, no API calls).

``BAAI/bge-small-en-v1.5`` gives 384-dimensional vectors. They are L2-normalised here, because the
Pinecone index uses ``dotproduct`` (needed for hybrid dense + sparse search), and dot products of
unit vectors are cosine similarities. See docs/01-architecture.md § 1.3 A.

Queries go through ``query_embed``, which applies the model's query instruction if it has one.
Passages go through ``passage_embed``. The sparse side (SPLADE) is here too, so the Pinecone store
and the local hybrid store used by the experiments encode text the same way, and so is the BM25
model of the Qdrant backend.
"""

import math
from collections.abc import Iterable, Sequence
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding

from taxlens.config import settings
from taxlens.once import load_once

BATCH_SIZE = 8  # as fast as 32 on a CPU, with 460 MB less at the peak


@load_once
def get_embedder() -> TextEmbedding:
    """The dense model, loaded once per process (downloaded to ``FASTEMBED_CACHE_PATH``)."""
    return TextEmbedding(
        settings.embedding_model,
        cache_dir=settings.fastembed_cache_path,
        threads=settings.embedding_threads,
    )


def _unit(vector: Iterable[float]) -> list[float]:
    values = [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm else values


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """One unit vector per passage, in order."""
    if not texts:
        return []
    vectors = get_embedder().passage_embed(list(texts), batch_size=BATCH_SIZE)
    return [_unit(v) for v in vectors]


def embed_query(text: str) -> list[float]:
    """The unit vector for a search query."""
    return _unit(next(iter(get_embedder().query_embed(text))))


# ── sparse (SPLADE): the keyword side of hybrid search ──────────────────────

# SPLADE scores all 30,522 vocabulary terms for every token, so memory grows with the batch: about
# 1.0 GB in all at 1, 2.0 GB at 4, 3.4 GB at 8. One at a time is as fast on a CPU, and it is what
# fits the 2 GiB indexer replica next to the other models.
SPARSE_BATCH = 1

Sparse = dict[str, list[Any]]  # {"indices": [...], "values": [...]}, as Pinecone takes it


@load_once
def get_sparse_embedder() -> SparseTextEmbedding:
    """The SPLADE model, loaded once per process (downloaded to ``FASTEMBED_CACHE_PATH``)."""
    return SparseTextEmbedding(
        settings.sparse_model,
        cache_dir=settings.fastembed_cache_path,
        threads=settings.embedding_threads,
    )


def embed_sparse(texts: Sequence[str]) -> list[Sparse]:
    """SPLADE vectors, computed locally (no API quota). Queries and passages use the same model."""
    if not texts:
        return []
    return [
        {"indices": e.indices.tolist(), "values": e.values.tolist()}
        for e in get_sparse_embedder().embed(list(texts), batch_size=SPARSE_BATCH)
    ]


@load_once
def get_bm25_embedder() -> SparseTextEmbedding:
    """BM25 for the Qdrant backend (``QDRANT_SPARSE_MODEL``): a tokenizer and stemmer, no network
    weights. Passages get BM25 term-frequency weights; the collection's IDF modifier adds the IDF
    on the server, so the weights stay right as the corpus grows."""
    return SparseTextEmbedding(
        settings.qdrant_sparse_model,
        cache_dir=settings.fastembed_cache_path,
        threads=settings.embedding_threads,
    )


def embed_bm25(texts: Sequence[str]) -> list[Sparse]:
    """BM25 passage vectors (term ids are hashes of the stemmed tokens)."""
    if not texts:
        return []
    return [
        {"indices": e.indices.tolist(), "values": e.values.tolist()}
        for e in get_bm25_embedder().embed(list(texts), batch_size=BATCH_SIZE)
    ]


def get_keyword_embedder() -> SparseTextEmbedding | None:
    """The sparse model the configured ``VECTOR_BACKEND`` encodes with: BM25 for Qdrant, SPLADE
    for Pinecone, none for Oracle (Oracle Text indexes the words itself). Warm-up and ``/ready``
    load this one only."""
    match settings.vector_backend:
        case "qdrant":
            return get_bm25_embedder()
        case "oracle":
            return None
    return get_sparse_embedder()


def embed_bm25_query(text: str) -> Sparse:
    """The query side of BM25: weight 1 per distinct term (the IDF comes from the server). Empty
    when every word is a stop word."""
    e = next(iter(get_bm25_embedder().query_embed(text)))
    return {"indices": e.indices.tolist(), "values": e.values.tolist()}
