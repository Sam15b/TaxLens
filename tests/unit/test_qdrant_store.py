"""QdrantStore on the in-process client (``QdrantClient(":memory:")``): no server, no models.

The keyword encoder is replaced by a tiny word-hash one, so these tests check the store's own
logic (collection layout, point ids, payloads, filters, errors). The ranking itself, with the real
BM25 and BGE models, is covered by tests/integration/test_vector_store_contract.py.
"""

import zlib
from collections.abc import Iterator, Sequence
from datetime import date
from typing import Any

import pytest

pytest.importorskip("qdrant_client", reason="uv sync --extra extensions")

from qdrant_client import QdrantClient, models  # noqa: E402

from taxlens.config import settings  # noqa: E402
from taxlens.retrieval import qdrant_store as qs  # noqa: E402
from taxlens.retrieval.base import (  # noqa: E402
    ChunkRecord,
    VectorStoreUnavailableError,
    chunk_id,
)

DIM = 4


def words(texts: Sequence[str]) -> list[qs.Sparse]:
    """One term per distinct lower-cased word, weight 1."""
    out = []
    for text in texts:
        terms = sorted({zlib.crc32(w.encode()) for w in text.lower().split()})
        out.append({"indices": terms, "values": [1.0] * len(terms)})
    return out


class WordStore(qs.QdrantStore):
    def sparse(self, texts: Sequence[str]) -> list[qs.Sparse]:
        return words(texts)


@pytest.fixture
def store() -> Iterator[WordStore]:
    client = QdrantClient(":memory:")
    s = WordStore(client, collection="chunks", dim=DIM)
    s.ensure_collection()
    yield s
    client.close()


def record(ws: str, doc: str, n: int, text: str, vec: list[float], **kw: Any) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id(doc, n),
        workspace_id=ws,
        document_id=doc,
        content=text,
        embedding=vec,
        doc_type=kw.pop("doc_type", "act"),
        **kw,
    )


# ── collection setup ───────────────────────────────────────────────────────────


def test_the_collection_has_a_cosine_dense_and_an_idf_sparse_vector(store: WordStore) -> None:
    params = store.client.get_collection("chunks").config.params
    assert isinstance(params.vectors, dict)
    dense = params.vectors[qs.DENSE]
    assert (dense.size, dense.distance) == (DIM, models.Distance.COSINE)
    assert params.sparse_vectors is not None
    assert params.sparse_vectors[qs.SPARSE].modifier == models.Modifier.IDF


def test_ensure_collection_keeps_an_existing_one_and_checks_its_size(store: WordStore) -> None:
    store.upsert([record("ws", "d", 0, "kept", [1.0, 0, 0, 0])])
    store.ensure_collection()
    assert store.count("ws") == 1
    with pytest.raises(RuntimeError, match="dense size 4, expected 384"):
        qs.QdrantStore(store.client, collection="chunks", dim=384).ensure_collection()


def test_payload_indexes_are_requested_for_the_tenant_and_keyword_fields() -> None:
    calls: list[tuple[str, Any]] = []

    class Recorder(QdrantClient):
        def create_payload_index(
            self, collection_name: str, field_name: str, *a: Any, **kw: Any
        ) -> Any:  # type: ignore[override]
            calls.append((field_name, a[0] if a else kw.get("field_schema")))

    qs.QdrantStore(Recorder(":memory:"), collection="c", dim=DIM).ensure_collection()
    assert [name for name, _ in calls] == ["workspace_id", "document_id", "section"]
    tenant = calls[0][1]
    assert isinstance(tenant, models.KeywordIndexParams) and tenant.is_tenant is True


# ── point ids and payloads ─────────────────────────────────────────────────────


def test_point_ids_are_stable_uuids_per_workspace() -> None:
    a = qs.point_id("ws-a", "doc#00000")
    assert a == qs.point_id("ws-a", "doc#00000")
    assert a != qs.point_id("ws-b", "doc#00000")
    assert len(a) == 36 and a.count("-") == 4


def test_payload_keeps_the_chunk_id_and_drops_nulls() -> None:
    c = record("ws", "doc", 3, "text", [1.0, 0, 0, 0], issued_on=date(2025, 3, 15), page=2)
    payload = qs.payload_for(c)
    assert payload["chunk_id"] == "doc#00003" and payload["text"] == "text"
    assert payload["issued_on"] == 20250315 and payload["suspicious"] is False
    assert "section" not in payload and "embedding" not in payload


# ── upsert and reads ───────────────────────────────────────────────────────────


def test_upsert_then_document_chunks_round_trips_the_record(store: WordStore) -> None:
    store.upsert(
        [
            record("ws", "doc", 1, "second", [0, 1.0, 0, 0], section="80C", page=4),
            record("ws", "doc", 0, "first", [1.0, 0, 0, 0], issued_on=date(2024, 4, 1)),
            record("ws", "other", 0, "other", [0, 0, 1.0, 0]),
        ]
    )
    found = store.document_chunks(document_id="doc", workspace_id="ws")
    assert [(h.chunk_id, h.content, h.score) for h in found] == [
        ("doc#00000", "first", 0.0),
        ("doc#00001", "second", 0.0),
    ]
    assert found[0].metadata["issued_on"] == "2024-04-01"
    assert found[1].metadata == {
        "workspace_id": "ws",
        "document_id": "doc",
        "doc_type": "act",
        "section": "80C",
        "page": 4,
        "suspicious": False,
    }
    assert store.document_count(document_id="doc", workspace_id="ws") == 2
    assert store.document_count(document_id="doc", workspace_id="elsewhere") == 0
    assert store.count("ws") == 3


def test_upsert_of_nothing_writes_nothing(store: WordStore) -> None:
    store.upsert([])
    assert store.count("ws") == 0


def test_document_chunks_pages_through_a_long_document(
    store: WordStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qs, "SCROLL_PAGE", 3)
    monkeypatch.setattr(qs, "UPSERT_BATCH", 4)
    store.upsert([record("ws", "doc", n, f"chunk {n}", [1.0, n, 0, 0]) for n in range(10)])
    found = store.document_chunks(document_id="doc", workspace_id="ws")
    assert [h.chunk_id for h in found] == [chunk_id("doc", n) for n in range(10)]


# ── errors and settings ────────────────────────────────────────────────────────


class Down:
    """A client whose server is gone."""

    def __getattr__(self, name: str) -> Any:
        def fail(*a: Any, **kw: Any) -> Any:
            raise ConnectionError("http://qdrant.internal:6333 refused")

        return fail


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.upsert([record("ws", "d", 0, "t", [1.0, 0, 0, 0])]),
        lambda s: s.document_chunks(document_id="d", workspace_id="ws"),
        lambda s: s.document_count(document_id="d", workspace_id="ws"),
        lambda s: s.count("ws"),
    ],
)
def test_a_failing_server_becomes_vector_store_unavailable(call: Any) -> None:
    s = WordStore(Down(), collection="c", dim=DIM)  # type: ignore[arg-type]
    with pytest.raises(VectorStoreUnavailableError) as err:
        call(s)
    assert "qdrant.internal" not in str(err.value)  # the host goes to the log only


def test_from_settings_builds_the_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "qdrant_url", ":memory:")
    monkeypatch.setattr(settings, "qdrant_collection", "from-settings")
    s = qs.QdrantStore.from_settings()
    assert s.client.collection_exists("from-settings") and s.dim == settings.embedding_dim
    s.ping()


def test_from_settings_reports_an_unreachable_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "qdrant_url", "http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(VectorStoreUnavailableError):
        qs.QdrantStore.from_settings()
