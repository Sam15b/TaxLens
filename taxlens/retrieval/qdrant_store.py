"""Extension backend: Qdrant, dense + BM25 sparse vectors in one collection.

- **One collection** for every workspace. Each point carries ``workspace_id`` in its payload, and
  every read filters on it (a tenant payload index makes that filter cheap). Pinecone keeps
  tenants apart with namespaces instead.
- **Named vectors**: ``dense`` (the shared BGE vector, cosine) and ``bm25`` (sparse). FastEmbed's
  ``Qdrant/bm25`` gives term-frequency weights and the collection's IDF modifier adds the IDF on
  the server, from the collection's own statistics.
- **Point ids** must be UUIDs or integers, and chunk ids (``{document_id}#00000``) are unique only
  within a workspace, so the point id is ``uuid5(workspace_id/chunk_id)`` and ``chunk_id`` is kept
  in the payload. Re-upserting a chunk replaces it; two workspaces never share a point.

See docs/09-extensions.md § 9.1.
"""

import logging
import uuid
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import batched
from typing import Any

from qdrant_client import QdrantClient, models

from taxlens.config import settings
from taxlens.retrieval.base import (
    ChunkRecord,
    SearchFilters,
    SearchHit,
    VectorStoreUnavailableError,
)
from taxlens.retrieval.fusion import RRF_K
from taxlens.retrieval.pinecone_filters import date_to_int, from_metadata, to_metadata
from taxlens.retrieval.query_parser import section_refs_in

log = logging.getLogger(__name__)

UNAVAILABLE = "The search index is unavailable right now; try again in a moment"
DENSE, SPARSE = "dense", "bm25"
UPSERT_BATCH = 128
SCROLL_PAGE = 256
BOOST_TOP_K = 10  # as in the Pinecone store
# Keyword payload indexes: the tenant filter on every read, and the filters that select one
# document (delete, review) or one section (the section boost).
TENANT_FIELD = "workspace_id"
KEYWORD_FIELDS = ("document_id", "section")

Sparse = dict[str, list[Any]]  # {"indices": [...], "values": [...]}


def point_id(workspace_id: str, chunk_id: str) -> str:
    """A stable UUID per (workspace, chunk): the same chunk id in two workspaces is two points."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{workspace_id}/{chunk_id}"))


def payload_for(c: ChunkRecord) -> dict[str, Any]:
    """The Pinecone metadata layout (no nulls, dates as ``yyyymmdd`` ints, the text as ``text``)
    plus ``chunk_id``, so the two backends filter and return the same fields."""
    return {**to_metadata(c), "chunk_id": c.id}


def _sparse_vector(s: Sparse) -> models.SparseVector:
    return models.SparseVector(indices=list(s["indices"]), values=list(s["values"]))


def _hit(point: Any, score: float) -> SearchHit:
    payload = dict(point.payload or {})
    cid = str(payload.pop("chunk_id", point.id))
    meta = from_metadata(payload)
    return SearchHit(
        chunk_id=cid,
        document_id=str(meta.get("document_id", cid.split("#")[0])),
        content=str(payload.get("text", "")),
        score=score,
        metadata=meta,
    )


def _match(key: str, value: Any) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _document_filter(document_id: str, workspace_id: str) -> models.Filter:
    return models.Filter(
        must=[_match(TENANT_FIELD, workspace_id), _match("document_id", document_id)]
    )


def _any(key: str, values: Sequence[str]) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))


def to_qdrant_filter(
    workspace_ids: Sequence[str], filters: SearchFilters | None, *, sections: Sequence[str] = ()
) -> models.Filter:
    """The workspaces (always) and the ``SearchFilters``, all of which must hold. Suspicious
    chunks are left out unless asked for; ``issued_after`` is inclusive, as in Pinecone.
    ``sections`` adds the section boost's condition."""
    f = filters or SearchFilters()
    must: list[models.Condition] = [_any(TENANT_FIELD, workspace_ids)]
    if not f.include_suspicious:
        must.append(_match("suspicious", False))
    if f.doc_types is not None:
        must.append(_any("doc_type", f.doc_types))
    if f.act is not None:
        must.append(_match("act", f.act))
    if f.sections is not None:
        must.append(_any("section", f.sections))
    if f.issued_after is not None:
        must.append(
            models.FieldCondition(
                key="issued_on", range=models.Range(gte=date_to_int(f.issued_after))
            )
        )
    if sections:
        must.append(_any("section", sections))
    return models.Filter(must=must)


def _rrf() -> models.RrfQuery:
    """Server-side Reciprocal Rank Fusion with the same constant as ``fusion.rrf_fuse``."""
    return models.RrfQuery(rrf=models.Rrf(k=RRF_K))


@contextmanager
def _qdrant_call() -> Iterator[None]:
    """Whatever the client raises becomes one error the API answers with a 503. The original
    names the server, so it goes to the log only."""
    try:
        yield
    except Exception as exc:
        log.warning("Qdrant failed: %s: %s", type(exc).__name__, str(exc)[:300])
        raise VectorStoreUnavailableError(UNAVAILABLE) from exc


class QdrantStore:
    def __init__(
        self,
        client: QdrantClient,
        *,
        collection: str,
        dim: int = 384,
        section_boost: bool = True,
    ) -> None:
        """``client`` is a ``QdrantClient`` (a server, or ``":memory:"`` in-process). Call
        ``ensure_collection()`` before the first write (``from_settings`` does)."""
        self.client = client
        self.collection = collection
        self.dim = dim
        self.section_boost = section_boost

    @classmethod
    def from_settings(cls) -> "QdrantStore":
        key = settings.qdrant_api_key
        client = QdrantClient(
            location=settings.qdrant_url, api_key=key.get_secret_value() if key else None
        )
        store = cls(
            client,
            collection=settings.qdrant_collection,
            dim=settings.embedding_dim,
            section_boost=settings.section_boost,
        )
        with _qdrant_call():
            store.ensure_collection()
        return store

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes unless it exists. An existing one must
        have the same dense dimension (a different embedding model needs a new collection)."""
        if self.client.collection_exists(self.collection):
            vectors = self.client.get_collection(self.collection).config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) and DENSE in vectors else None
            if size != self.dim:
                raise RuntimeError(
                    f"Qdrant collection {self.collection!r} has dense size {size}, expected "
                    f"{self.dim}: set QDRANT_COLLECTION to a new name and re-seed"
                )
            return
        try:
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        except Exception:
            if not self.client.collection_exists(self.collection):
                raise
            return  # another process (the API or the worker) created it first
        with warnings.catch_warnings():
            # The in-process mode has no payload indexes and says so; a server builds them.
            warnings.filterwarnings("ignore", "Payload indexes have no effect", UserWarning)
            self.client.create_payload_index(
                self.collection,
                TENANT_FIELD,
                models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            )
            for field in KEYWORD_FIELDS:
                self.client.create_payload_index(
                    self.collection, field, models.PayloadSchemaType.KEYWORD
                )

    def sparse(self, texts: Sequence[str]) -> list[Sparse]:
        """BM25 passage vectors, computed locally."""
        from taxlens.llm.embeddings import embed_bm25

        return embed_bm25(texts)

    def sparse_query(self, text: str) -> Sparse:
        """The query's BM25 terms (weight 1 each; the server applies the IDF)."""
        from taxlens.llm.embeddings import embed_bm25_query

        return embed_bm25_query(text)

    # ── writes ──────────────────────────────────────────────────────────────

    def upsert(self, chunks: Sequence[ChunkRecord]) -> None:
        """Write the chunks and wait until they are searchable (``wait=True``): Qdrant is
        consistent after the call, unlike Pinecone."""
        if not chunks:
            return
        sparse = self.sparse([c.content for c in chunks])
        points = [
            models.PointStruct(
                id=point_id(c.workspace_id, c.id),
                vector={DENSE: list(c.embedding), SPARSE: _sparse_vector(s)},
                payload=payload_for(c),
            )
            for c, s in zip(chunks, sparse, strict=True)
        ]
        for batch in batched(points, UPSERT_BATCH):
            with _qdrant_call():
                self.client.upsert(self.collection, points=list(batch), wait=True)

    def delete_document(self, *, document_id: str, workspace_id: str) -> int:
        """Delete the document's points (a ``document_id`` filter, in that workspace only);
        returns how many there were."""
        flt = _document_filter(document_id, workspace_id)
        with _qdrant_call():
            n = self.client.count(self.collection, count_filter=flt, exact=True).count
            if n:
                self.client.delete(
                    self.collection, points_selector=models.FilterSelector(filter=flt), wait=True
                )
        return n

    def delete_namespace(self, workspace_id: str) -> None:
        """Delete every point of one workspace (the equivalent of a Pinecone namespace)."""
        flt = models.Filter(must=[_match(TENANT_FIELD, workspace_id)])
        with _qdrant_call():
            self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=flt), wait=True
            )

    # ── reads ───────────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        workspace_ids: Sequence[str],
        k: int = 8,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        """One ``query_points`` call: dense and BM25 prefetches fused by RRF on the server.

        When the question names a section, that fused list is itself a prefetch, and a second
        one, the same search limited to the named sections, is fused with it. That mirrors the
        Pinecone store (RRF of the hybrid list and the boost list), so the boost gets half of the
        vote rather than a third, and an exact section match lands near the top.
        """
        workspaces = list(dict.fromkeys(workspace_ids))
        if not workspaces:
            return []
        flt = to_qdrant_filter(workspaces, filters)
        sparse = self.sparse_query(query_text)
        main = self._legs(query_vector, sparse, flt, limit=max(3 * k, 20))
        refs = section_refs_in(query_text) if self.section_boost else []
        if refs and not (filters and filters.sections):
            in_section = to_qdrant_filter(workspaces, filters, sections=refs)
            boost = self._legs(query_vector, sparse, in_section, limit=BOOST_TOP_K)
            main = [
                models.Prefetch(prefetch=main, query=_rrf(), limit=max(3 * k, 20)),
                models.Prefetch(prefetch=boost, query=_rrf(), limit=BOOST_TOP_K),
            ]
        with _qdrant_call():
            res = self.client.query_points(
                self.collection, prefetch=main, query=_rrf(), limit=k, with_payload=True
            )
        return [_hit(p, p.score) for p in res.points]

    @staticmethod
    def _legs(
        dense: list[float], sparse: Sparse, flt: models.Filter, *, limit: int
    ) -> list[models.Prefetch]:
        """The dense prefetch, plus the BM25 one unless the query has no terms (all stop
        words)."""
        legs = [models.Prefetch(query=list(dense), using=DENSE, filter=flt, limit=limit)]
        if sparse["indices"]:
            legs.append(
                models.Prefetch(query=_sparse_vector(sparse), using=SPARSE, filter=flt, limit=limit)
            )
        return legs

    def document_chunks(self, *, document_id: str, workspace_id: str) -> list[SearchHit]:
        """Scroll the document's points (in that workspace only), then sort them by chunk id."""
        hits: list[SearchHit] = []
        offset: Any = None
        with _qdrant_call():
            while True:
                points, offset = self.client.scroll(
                    self.collection,
                    scroll_filter=_document_filter(document_id, workspace_id),
                    limit=SCROLL_PAGE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                hits += [_hit(p, 0.0) for p in points]
                if offset is None:
                    break
        return sorted(hits, key=lambda h: h.chunk_id)

    def document_count(self, *, document_id: str, workspace_id: str) -> int:
        """How many of the document's chunks are stored (exact: Qdrant has no visibility lag)."""
        with _qdrant_call():
            return self.client.count(
                self.collection,
                count_filter=_document_filter(document_id, workspace_id),
                exact=True,
            ).count

    def count(self, workspace_id: str) -> int:
        """Chunks in one workspace."""
        with _qdrant_call():
            return self.client.count(
                self.collection,
                count_filter=models.Filter(must=[_match(TENANT_FIELD, workspace_id)]),
                exact=True,
            ).count

    def ping(self) -> None:
        """Raise unless the server answers and the collection exists (``GET /ready``)."""
        self.client.get_collection(self.collection)
