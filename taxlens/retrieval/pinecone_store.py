"""Pinecone serverless hybrid store: one index, dense (BGE) + sparse (SPLADE) per record.

- **Namespaces** isolate tenants: ``public`` for the government corpus, ``ws-<id>`` per client
  workspace, both behind an optional prefix (CI and tests use a throwaway one).
- **Hybrid scoring**: the query's dense and sparse parts are weighted by ``alpha`` before the
  query, so ``score = alpha·dense + (1 − alpha)·sparse`` on the dotproduct index.
- **Section boost**: when the question names a section, a second query filtered to it runs, and
  the two rankings are merged with RRF, so an exact section match gets close to the top.

See docs/01-architecture.md § 1.3 B.
"""

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import batched
from typing import Any

from taxlens.config import settings
from taxlens.retrieval.base import (
    ChunkRecord,
    SearchFilters,
    SearchHit,
    VectorStoreUnavailableError,
)
from taxlens.retrieval.fusion import rrf_fuse
from taxlens.retrieval.pinecone_filters import from_metadata, to_metadata, to_pinecone_filter
from taxlens.retrieval.query_parser import section_refs_in
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

log = logging.getLogger(__name__)

UNAVAILABLE = "The search index is unavailable right now; try again in a moment"
UPSERT_BATCH = 100  # records per request: stays under Pinecone's 2 MB request limit
BOOST_TOP_K = 10
FETCH_BATCH = 100  # ids per fetch: they go in the URL

Sparse = dict[str, list[Any]]  # {"indices": [...], "values": [...]}


def namespace_for(workspace_id: str) -> str:
    name = PUBLIC_WORKSPACE_ID if workspace_id == PUBLIC_WORKSPACE_ID else f"ws-{workspace_id}"
    return f"{settings.pinecone_namespace_prefix}{name}"


def scale(dense: Sequence[float], sparse: Sparse, alpha: float) -> tuple[list[float], Sparse]:
    """Weight the query: ``alpha`` on the dense part, ``1 − alpha`` on the sparse part."""
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return (
        [v * alpha for v in dense],
        {"indices": list(sparse["indices"]), "values": [v * (1 - alpha) for v in sparse["values"]]},
    )


Match = tuple[str, Any]  # (workspace id of the namespace it came from, Pinecone match)


def _key(workspace_id: str, match: Any) -> str:
    """Pool key: chunk ids are unique within a namespace, not across them."""
    return f"{workspace_id}/{match.id}"


def _hit(workspace_id: str, match: Any, score: float) -> SearchHit:
    meta = from_metadata(dict(match.metadata or {}))
    # The namespace that answered is the authority on the workspace, not the stored metadata.
    meta["workspace_id"] = workspace_id
    return SearchHit(
        chunk_id=match.id,
        document_id=str(meta.get("document_id", match.id.split("#")[0])),
        content=str((match.metadata or {}).get("text", "")),
        score=score,
        metadata=meta,
    )


@contextmanager
def _pinecone_call() -> Iterator[None]:
    """Whatever Pinecone raises (after the SDK's own retries) becomes one error the API answers
    with a 503. The original names the index host, so it goes to the log only."""
    try:
        yield
    except Exception as exc:
        log.warning("Pinecone failed: %s: %s", type(exc).__name__, str(exc)[:300])
        raise VectorStoreUnavailableError(UNAVAILABLE) from exc


class PineconeStore:
    def __init__(self, index: Any, *, alpha: float = 0.5, section_boost: bool = True) -> None:
        """``index`` is a Pinecone data-plane client (``Pinecone(...).Index(name)``)."""
        self.index = index
        self.alpha = alpha
        self.section_boost = section_boost

    @classmethod
    def from_settings(cls) -> "PineconeStore":
        from pinecone import Pinecone

        if settings.pinecone_api_key is None:
            raise RuntimeError("PINECONE_API_KEY is not set (add it to .env)")
        pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
        return cls(
            pc.Index(settings.pinecone_index),
            alpha=settings.hybrid_alpha,
            section_boost=settings.section_boost,
        )

    def sparse(self, texts: Sequence[str]) -> list[Sparse]:
        """SPLADE vectors, computed locally (no API quota)."""
        from taxlens.llm.embeddings import embed_sparse

        return embed_sparse(texts)

    # ── writes ──────────────────────────────────────────────────────────────

    def upsert(self, chunks: Sequence[ChunkRecord]) -> None:
        by_ns: dict[str, list[ChunkRecord]] = {}
        for c in chunks:
            by_ns.setdefault(namespace_for(c.workspace_id), []).append(c)
        for ns, group in by_ns.items():
            sparse = self.sparse([c.content for c in group])
            records = [
                {"id": c.id, "values": c.embedding, "sparse_values": s, "metadata": to_metadata(c)}
                for c, s in zip(group, sparse, strict=True)
            ]
            for batch in batched(records, UPSERT_BATCH):
                self.index.upsert(vectors=list(batch), namespace=ns, show_progress=False)

    def delete_document(self, *, document_id: str, workspace_id: str) -> int:
        """Delete every chunk whose id starts with ``{document_id}#``; returns how many."""
        ns, deleted = namespace_for(workspace_id), 0
        with _pinecone_call():
            for page in self.index.list(prefix=f"{document_id}#", namespace=ns):
                ids = [v.id for v in page.vectors]
                if ids:
                    self.index.delete(ids=ids, namespace=ns)
                    deleted += len(ids)
        return deleted

    def document_chunks(self, *, document_id: str, workspace_id: str) -> list[SearchHit]:
        """List the ids by prefix, then fetch them (at most ``FETCH_BATCH`` per request)."""
        ns = namespace_for(workspace_id)
        hits = []
        with _pinecone_call():
            ids = sorted(
                v.id
                for page in self.index.list(prefix=f"{document_id}#", namespace=ns)
                for v in page.vectors
            )
            for batch in batched(ids, FETCH_BATCH):
                fetched = self.index.fetch(ids=list(batch), namespace=ns).vectors
                hits += [_hit(workspace_id, fetched[i], 0.0) for i in batch if i in fetched]
        return hits

    def document_count(self, *, document_id: str, workspace_id: str) -> int:
        """How many of the document's chunks can be listed now. Eventually consistent: just after
        an upsert it is lower than what was stored."""
        with _pinecone_call():
            pages = self.index.list(prefix=f"{document_id}#", namespace=namespace_for(workspace_id))
            return sum(len(page.vectors) for page in pages)

    def delete_namespace(self, workspace_id: str) -> None:
        """Delete a whole workspace (``index.delete(delete_all=True)`` on its namespace)."""
        self.index.delete(delete_all=True, namespace=namespace_for(workspace_id))

    def ping(self) -> None:
        """Raise unless the index answers (``GET /ready``): one cheap ``describe_index_stats``."""
        self.index.describe_index_stats()

    def count(self, workspace_id: str) -> int:
        """Vectors in a workspace's namespace (eventually consistent: poll after upserts)."""
        stats = self.index.describe_index_stats()
        summary = stats.namespaces.get(namespace_for(workspace_id))
        return int(summary.vector_count) if summary is not None else 0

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
        if not workspace_ids:
            return []
        dense, sparse = scale(query_vector, self.sparse([query_text])[0], self.alpha)
        flt = to_pinecone_filter(filters)
        workspaces = list(dict.fromkeys(workspace_ids))

        main = self._query(workspaces, dense, sparse, flt, top_k=max(3 * k, 20))
        rankings = [[_key(*wm) for wm in main]]
        pool = {_key(*wm): wm for wm in main}
        refs = section_refs_in(query_text) if self.section_boost else []
        if refs and not (filters and filters.sections):
            boosted = self._query(
                workspaces, dense, sparse, {**flt, "section": {"$in": refs}}, top_k=BOOST_TOP_K
            )
            rankings.append([_key(*wm) for wm in boosted])
            pool.update({_key(*wm): wm for wm in boosted})
        return [_hit(*pool[key], score) for key, score in rrf_fuse(*rankings)[:k]]

    def _query(
        self,
        workspace_ids: Sequence[str],
        dense: list[float],
        sparse: Sparse,
        flt: dict[str, Any],
        top_k: int,
    ) -> list[Match]:
        """Query each workspace's namespace and merge by score (scores are comparable within one
        index). Each match keeps the workspace whose namespace returned it."""
        matches: list[Match] = []
        for ws in workspace_ids:
            with _pinecone_call():
                res = self.index.query(
                    namespace=namespace_for(ws),
                    vector=dense,
                    sparse_vector=sparse if sparse["indices"] else None,
                    top_k=top_k,
                    filter=flt or None,
                    include_metadata=True,
                )
            matches.extend((ws, m) for m in res.matches)
        return sorted(matches, key=lambda wm: wm[1].score, reverse=True)[:top_k]
