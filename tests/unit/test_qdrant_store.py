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
    SearchFilters,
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

    def sparse_query(self, text: str) -> qs.Sparse:
        return words([text])[0]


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


# ── search ─────────────────────────────────────────────────────────────────────


def search(store: WordStore, q: str, vec: list[float], ws: list[str], **kw: Any) -> list[str]:
    return [
        h.chunk_id
        for h in store.hybrid_search(query_text=q, query_vector=vec, workspace_ids=ws, **kw)
    ]


def test_the_filter_always_holds_the_workspaces_and_hides_suspicious_chunks() -> None:
    flt = qs.to_qdrant_filter(["a", "b"], None)
    assert flt.must == [
        models.FieldCondition(key="workspace_id", match=models.MatchAny(any=["a", "b"])),
        models.FieldCondition(key="suspicious", match=models.MatchValue(value=False)),
    ]
    every = qs.to_qdrant_filter(
        ["a"],
        SearchFilters(
            doc_types=["act"],
            act="GST",
            sections=["9"],
            issued_after=date(2025, 3, 15),
            include_suspicious=True,
        ),
        sections=["80C"],
    )
    assert isinstance(every.must, list)
    assert [c.key for c in every.must] == [  # type: ignore[union-attr]
        "workspace_id",
        "doc_type",
        "act",
        "section",
        "issued_on",
        "section",
    ]
    assert every.must[4].range == models.Range(gte=20250315)  # type: ignore[union-attr]


def test_hits_carry_the_chunk_and_its_metadata(store: WordStore) -> None:
    store.upsert(
        [record("ws", "doc", 0, "fees for professional services", [1.0, 0, 0, 0], section="194J")]
    )
    (hit,) = store.hybrid_search(
        query_text="professional fees", query_vector=[1.0, 0, 0, 0], workspace_ids=["ws"]
    )
    assert (hit.chunk_id, hit.document_id, hit.content) == (
        "doc#00000",
        "doc",
        "fees for professional services",
    )
    assert hit.metadata["section"] == "194J" and hit.metadata["workspace_id"] == "ws"
    assert "chunk_id" not in hit.metadata and "text" not in hit.metadata
    assert hit.score > 0


def test_search_reads_only_the_given_workspaces(store: WordStore) -> None:
    store.upsert(
        [
            record("a", "doc", 0, "secret of a", [1.0, 0, 0, 0]),
            record("b", "doc", 0, "rent of b", [0.9, 0.1, 0, 0]),
        ]
    )
    assert search(store, "secret", [1.0, 0, 0, 0], ["b"]) == ["doc#00000"]
    assert (
        store.hybrid_search(query_text="secret", query_vector=[1.0, 0, 0, 0], workspace_ids=["b"])[
            0
        ].content
        == "rent of b"
    )
    assert search(store, "secret", [1.0, 0, 0, 0], ["c"]) == []
    both = store.hybrid_search(
        query_text="secret", query_vector=[1.0, 0, 0, 0], workspace_ids=["a", "b", "a"]
    )
    assert [h.metadata["workspace_id"] for h in both] == ["a", "b"]


def test_no_workspaces_means_no_hits_and_no_request() -> None:
    s = WordStore(Down(), collection="c", dim=DIM)  # type: ignore[arg-type]
    assert s.hybrid_search(query_text="q", query_vector=[1.0, 0, 0, 0], workspace_ids=[]) == []


def test_keywords_outrank_a_closer_dense_vector(store: WordStore) -> None:
    store.upsert(
        [
            record("ws", "doc", 0, "payments to contractors", [1.0, 0, 0, 0]),
            record("ws", "doc", 1, "zoo exemption notification", [0.8, 0.6, 0, 0]),
            record("ws", "doc", 2, "pure labour contracts", [0.6, 0.8, 0, 0]),
        ]
    )
    # Dense ranks 0, 1, 2; only chunk 1 has the words. RRF: 1/62 + 1/61 beats 1/61.
    assert search(store, "zoo exemption", [1.0, 0, 0, 0], ["ws"])[0] == "doc#00001"
    # A query with no terms is dense only.
    assert search(store, "", [1.0, 0, 0, 0], ["ws"]) == ["doc#00000", "doc#00001", "doc#00002"]


def section_data(store: WordStore) -> None:
    store.upsert(
        [
            record("ws", "act", 0, "what section about fees", [1.0, 0, 0, 0], section="194C"),
            record("ws", "act", 1, "fees about contractors", [0.9, 0.44, 0, 0], section="194C"),
            record("ws", "act", 2, "tds rates", [0, 0, 1.0, 0], section="194J"),
        ]
    )


QUESTION = "what does section 194J say about fees"


def test_naming_a_section_lifts_its_chunks_to_the_top(store: WordStore) -> None:
    section_data(store)
    # Hybrid alone ranks the 194J chunk last; RRF with the section-only list puts it first.
    assert search(store, QUESTION, [1.0, 0, 0, 0], ["ws"])[0] == "act#00002"
    store.section_boost = False
    assert search(store, QUESTION, [1.0, 0, 0, 0], ["ws"])[-1] == "act#00002"


def test_no_boost_when_the_filters_already_pick_sections(store: WordStore) -> None:
    section_data(store)
    only = SearchFilters(sections=["194C"])
    assert search(store, QUESTION, [1.0, 0, 0, 0], ["ws"], filters=only) == [
        "act#00000",
        "act#00001",
    ]


def test_search_filters_apply(store: WordStore) -> None:
    store.upsert(
        [
            record("ws", "d", 0, "old circular", [1.0, 0, 0, 0], issued_on=date(2020, 1, 1)),
            record("ws", "d", 1, "new circular", [1.0, 0, 0, 0], issued_on=date(2025, 3, 15)),
            record("ws", "d", 2, "flagged circular", [1.0, 0, 0, 0], suspicious=True),
        ]
    )
    assert sorted(search(store, "circular", [1.0, 0, 0, 0], ["ws"])) == ["d#00000", "d#00001"]
    since = SearchFilters(issued_after=date(2025, 3, 15))
    assert search(store, "circular", [1.0, 0, 0, 0], ["ws"], filters=since) == ["d#00001"]
    flagged = SearchFilters(include_suspicious=True)
    assert len(search(store, "circular", [1.0, 0, 0, 0], ["ws"], filters=flagged)) == 3
    assert len(search(store, "circular", [1.0, 0, 0, 0], ["ws"], k=1)) == 1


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
        lambda s: s.hybrid_search(
            query_text="q", query_vector=[1.0, 0, 0, 0], workspace_ids=["ws"]
        ),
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


@pytest.mark.filterwarnings("ignore:Failed to obtain server version")
def test_from_settings_reports_an_unreachable_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "qdrant_url", "http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(VectorStoreUnavailableError):
        qs.QdrantStore.from_settings()


# ── deletes ────────────────────────────────────────────────────────────────────


def test_delete_document_removes_its_chunks_in_that_workspace_only(store: WordStore) -> None:
    store.upsert(
        [
            *[record("ws", "doc", n, f"chunk {n}", [1.0, n, 0, 0]) for n in range(3)],
            record("ws", "keep", 0, "kept", [1.0, 0, 0, 0]),
            record("other", "doc", 0, "same id elsewhere", [1.0, 0, 0, 0]),
        ]
    )
    assert store.delete_document(document_id="doc", workspace_id="ws") == 3
    assert store.document_chunks(document_id="doc", workspace_id="ws") == []
    assert store.count("ws") == 1 and store.count("other") == 1
    assert store.delete_document(document_id="doc", workspace_id="ws") == 0


def test_delete_namespace_removes_one_workspace(store: WordStore) -> None:
    store.upsert(
        [
            record("a", "doc", 0, "of a", [1.0, 0, 0, 0]),
            record("b", "doc", 0, "of b", [1.0, 0, 0, 0]),
        ]
    )
    store.delete_namespace("a")
    assert store.count("a") == 0 and store.count("b") == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.delete_document(document_id="d", workspace_id="ws"),
        lambda s: s.delete_namespace("ws"),
    ],
)
def test_a_failing_server_during_a_delete_becomes_unavailable(call: Any) -> None:
    with pytest.raises(VectorStoreUnavailableError):
        call(WordStore(Down(), collection="c", dim=DIM))  # type: ignore[arg-type]


# ── factory ────────────────────────────────────────────────────────────────────


@pytest.fixture
def qdrant_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from taxlens.retrieval.factory import get_vector_store

    monkeypatch.setattr(settings, "vector_backend", "qdrant")
    monkeypatch.setattr(settings, "qdrant_url", ":memory:")
    get_vector_store.cache_clear()
    yield
    get_vector_store.cache_clear()


@pytest.mark.usefixtures("qdrant_settings")
def test_the_factory_builds_a_qdrant_store() -> None:
    from taxlens.retrieval.factory import get_vector_store

    store = get_vector_store()
    assert isinstance(store, qs.QdrantStore)
    assert store.collection == settings.qdrant_collection
    assert store.section_boost is settings.section_boost


@pytest.mark.usefixtures("qdrant_settings")
def test_the_factory_says_how_to_install_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from taxlens.retrieval.factory import get_vector_store

    monkeypatch.setitem(sys.modules, "qdrant_client", None)  # as if it weren't installed
    monkeypatch.delitem(sys.modules, "taxlens.retrieval.qdrant_store")
    with pytest.raises(RuntimeError, match="uv sync --extra extensions"):
        get_vector_store()
