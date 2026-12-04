"""An in-memory hybrid store that ranks like the Pinecone one, for offline retrieval experiments.

The Pinecone index uses ``dotproduct`` on unit BGE vectors plus SPLADE weights, with the query
scaled by ``alpha``, so a record scores ``alpha·dense + (1 − alpha)·sparse``. This store computes
the same score exactly (numpy over the dense matrix, an inverted index over the sparse weights) and
runs the same RRF section boost. The retrieval experiments (docs/experiments/) run on it: no
Pinecone key, no network, no write quota, and the same models, so an alpha sweep measures the same
trade-off as the live index. The one difference: Pinecone's serverless search is approximate,
this one is exact.

    store = HybridMemoryStore(alpha=0.5, section_boost=True)   # SPLADE from taxlens.llm.embeddings
    store.upsert(records)                                       # sparse vectors computed here
    store.hybrid_search(query_text=..., query_vector=..., workspace_ids=["public"], k=8)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import date
from typing import Any

import numpy as np

from taxlens.retrieval.base import ChunkRecord, SearchFilters, SearchHit
from taxlens.retrieval.fusion import rrf_fuse
from taxlens.retrieval.memory_store import _matches, _metadata
from taxlens.retrieval.query_parser import section_refs_in

BOOST_TOP_K = 10  # as in the Pinecone store

Sparse = dict[str, list[Any]]
SparseEncoder = Callable[[Sequence[str]], list[Sparse]]


def _default_encoder(texts: Sequence[str]) -> list[Sparse]:
    from taxlens.llm.embeddings import embed_sparse

    return embed_sparse(texts)


class HybridMemoryStore:
    def __init__(
        self,
        *,
        alpha: float = 0.5,
        section_boost: bool = True,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        self.alpha = alpha
        self.section_boost = section_boost
        self.encode = sparse_encoder or _default_encoder
        self.records: list[ChunkRecord] = []
        self.sparse_vectors: list[Sparse] = []
        self._dense: np.ndarray | None = None
        self._postings: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        self._query_sparse: dict[str, Sparse] = {}

    # ── writes ──────────────────────────────────────────────────────────────

    def upsert(self, chunks: Sequence[ChunkRecord], sparse: Sequence[Sparse] | None = None) -> None:
        """Add or replace chunks. ``sparse`` (one per chunk) skips encoding, e.g. from a cache."""
        vectors = list(sparse) if sparse is not None else self.encode([c.content for c in chunks])
        position = {r.id: i for i, r in enumerate(self.records)}
        for c, s in zip(chunks, vectors, strict=True):
            if c.id in position:
                self.records[position[c.id]], self.sparse_vectors[position[c.id]] = c, s
            else:
                position[c.id] = len(self.records)
                self.records.append(c)
                self.sparse_vectors.append(s)
        self._dense = self._postings = None

    def _drop(self, doomed: Callable[[ChunkRecord], bool]) -> int:
        keep = [i for i, r in enumerate(self.records) if not doomed(r)]
        deleted = len(self.records) - len(keep)
        self.records = [self.records[i] for i in keep]
        self.sparse_vectors = [self.sparse_vectors[i] for i in keep]
        self._dense = self._postings = None
        return deleted

    def delete_document(self, *, document_id: str, workspace_id: str) -> int:
        return self._drop(
            lambda r: r.workspace_id == workspace_id and r.id.startswith(f"{document_id}#")
        )

    def delete_namespace(self, workspace_id: str) -> None:
        self._drop(lambda r: r.workspace_id == workspace_id)

    def document_chunks(self, *, document_id: str, workspace_id: str) -> list[SearchHit]:
        mine = (
            r
            for r in self.records
            if r.workspace_id == workspace_id and r.id.startswith(f"{document_id}#")
        )
        return [
            SearchHit(r.id, r.document_id, r.content, 0.0, _metadata(r))
            for r in sorted(mine, key=lambda r: r.id)
        ]

    def count(self, workspace_id: str) -> int:
        return sum(r.workspace_id == workspace_id for r in self.records)

    # ── reads ───────────────────────────────────────────────────────────────

    def _index(self) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
        if self._dense is None or self._postings is None:
            self._dense = np.array([r.embedding for r in self.records], dtype=np.float32)
            lists: dict[int, tuple[list[int], list[float]]] = {}
            for row, s in enumerate(self.sparse_vectors):
                for token, weight in zip(s["indices"], s["values"], strict=True):
                    rows, weights = lists.setdefault(int(token), ([], []))
                    rows.append(row)
                    weights.append(float(weight))
            self._postings = {
                t: (np.array(r, dtype=np.int64), np.array(w, dtype=np.float32))
                for t, (r, w) in lists.items()
            }
        return self._dense, self._postings

    def scores(self, query_text: str, query_vector: Sequence[float]) -> np.ndarray:
        """``alpha·dense + (1 − alpha)·sparse`` for every record, in insertion order."""
        if not 0 <= self.alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        dense, postings = self._index()
        total = self.alpha * (dense @ np.asarray(query_vector, dtype=np.float32))
        if query_text not in self._query_sparse:
            self._query_sparse[query_text] = self.encode([query_text])[0]
        q = self._query_sparse[query_text]
        sparse = np.zeros(len(self.records), dtype=np.float32)
        for token, weight in zip(q["indices"], q["values"], strict=True):
            if (hit := postings.get(int(token))) is not None:
                sparse[hit[0]] += float(weight) * hit[1]
        return total + (1 - self.alpha) * sparse

    def _top(self, scores: np.ndarray, rows: list[int], top_k: int) -> list[int]:
        return sorted(rows, key=lambda i: -scores[i])[:top_k]

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        workspace_ids: Sequence[str],
        k: int = 8,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        wanted = set(workspace_ids)
        if not wanted or not self.records:
            return []
        scores = self.scores(query_text, query_vector)
        rows = [
            i
            for i, r in enumerate(self.records)
            if r.workspace_id in wanted and _matches(r, filters)
        ]
        main = self._top(scores, rows, max(3 * k, 20))
        rankings = [[self.records[i].id for i in main]]
        refs = section_refs_in(query_text) if self.section_boost else []
        if refs and not (filters and filters.sections):
            in_section = [i for i in rows if self.records[i].section in refs]
            rankings.append(
                [self.records[i].id for i in self._top(scores, in_section, BOOST_TOP_K)]
            )
        by_id = {r.id: r for r in self.records}
        return [
            SearchHit(
                chunk_id=cid,
                document_id=by_id[cid].document_id,
                content=by_id[cid].content,
                score=score,
                metadata=_metadata(by_id[cid]),
            )
            for cid, score in rrf_fuse(*rankings)[:k]
        ]

    # ── cache ───────────────────────────────────────────────────────────────

    def dump(self) -> list[dict[str, Any]]:
        """JSON-ready rows (record fields + ``sparse``), for caching an embedded corpus."""
        return [
            asdict(r) | {"sparse": s}
            for r, s in zip(self.records, self.sparse_vectors, strict=True)
        ]

    def load(self, rows: Sequence[dict[str, Any]]) -> None:
        records, sparse = [], []
        for row in rows:
            d = dict(row)
            sparse.append(d.pop("sparse"))
            if isinstance(d.get("issued_on"), str):
                d["issued_on"] = date.fromisoformat(d["issued_on"])
            records.append(ChunkRecord(**d))
        self.upsert(records, sparse)
