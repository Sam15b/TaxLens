import json
from collections.abc import Sequence
from datetime import date

import pytest

from taxlens.retrieval.base import ChunkRecord, SearchFilters, chunk_id
from taxlens.retrieval.hybrid_memory_store import BOOST_TOP_K, HybridMemoryStore

VOCAB = {"deduction": 1, "tds": 2, "gst": 3, "premia": 4}


def keyword_sparse(texts: Sequence[str]) -> list[dict[str, list[float]]]:
    """A toy SPLADE: weight 1 per known word."""
    out = []
    for t in texts:
        ids = sorted({VOCAB[w] for w in t.lower().split() if w in VOCAB})
        out.append({"indices": ids, "values": [1.0] * len(ids)})
    return out


def rec(doc: str, text: str, dense: list[float], ws: str = "public", **kw: object) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id(doc, 0),
        workspace_id=ws,
        document_id=doc,
        content=text,
        embedding=dense,
        doc_type=str(kw.pop("doc_type", "act")),
        **kw,  # type: ignore[arg-type]
    )


@pytest.fixture
def store() -> HybridMemoryStore:
    s = HybridMemoryStore(alpha=0.5, sparse_encoder=keyword_sparse)
    s.upsert(
        [
            rec("dense", "about something else", [1.0, 0.0]),  # dense match only
            rec("sparse", "deduction tds", [0.0, 1.0]),  # keyword match only
            rec("other", "gst", [0.0, 1.0], ws="w1"),
        ]
    )
    return s


def search(s: HybridMemoryStore, q: str = "deduction tds", **kw: object) -> list[str]:
    hits = s.hybrid_search(
        query_text=q,
        query_vector=[1.0, 0.0],
        workspace_ids=kw.pop("ws", ["public"]),  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )
    return [h.document_id for h in hits]


def test_score_is_alpha_dense_plus_one_minus_alpha_sparse(store: HybridMemoryStore) -> None:
    store.alpha = 0.25
    scores = store.scores("deduction tds", [1.0, 0.0])
    assert scores.tolist() == pytest.approx([0.25, 0.75 * 2, 0.0])


@pytest.mark.parametrize(("alpha", "first"), [(1.0, "dense"), (0.0, "sparse")])
def test_alpha_moves_the_ranking(store: HybridMemoryStore, alpha: float, first: str) -> None:
    store.alpha = alpha
    assert search(store)[0] == first


def test_workspaces_and_filters_are_respected(store: HybridMemoryStore) -> None:
    assert "other" not in search(store)
    assert search(store, ws=["w1"]) == ["other"]
    assert search(store, ws=[]) == []
    assert search(store, filters=SearchFilters(doc_types=["circular"])) == []


def test_section_boost_pulls_the_named_section_up() -> None:
    s = HybridMemoryStore(alpha=1.0, sparse_encoder=keyword_sparse)
    noise = [
        ChunkRecord(chunk_id(f"n{i}", 0), "public", f"n{i}", "x", [1.0, 0.0], "act", section="1")
        for i in range(30)
    ]
    target = ChunkRecord(chunk_id("t", 0), "public", "t", "x", [0.0, 1.0], "act", section="194J")
    s.upsert([*noise, target])
    assert "t" in search(s, q="TDS under section 194J", k=3)
    s.section_boost = False
    assert "t" not in search(s, q="TDS under section 194J", k=3)
    assert BOOST_TOP_K == 10


def test_upsert_replaces_and_delete_removes(store: HybridMemoryStore) -> None:
    store.upsert([rec("dense", "deduction", [1.0, 0.0])])
    assert store.count("public") == 2
    assert store.delete_document(document_id="dense", workspace_id="public") == 1
    assert search(store) == ["sparse"]


def test_dump_and_load_round_trip_without_re_encoding(store: HybridMemoryStore) -> None:
    store.upsert([rec("dated", "premia", [0.5, 0.5], issued_on=date(2025, 1, 2))])
    rows = json.loads(json.dumps(store.dump(), default=str))

    def no_passages(texts: Sequence[str]) -> list[dict[str, list[float]]]:
        assert len(texts) == 1, "only the query should be encoded"
        return keyword_sparse(texts)

    copy = HybridMemoryStore(alpha=0.5, sparse_encoder=no_passages)
    copy.load(rows)
    assert search(copy, q="premia")[0] == "dated"
    assert copy.records[-1].issued_on == date(2025, 1, 2)


def test_delete_namespace_removes_one_workspace(store: HybridMemoryStore) -> None:
    store.delete_namespace("w1")
    assert store.count("w1") == 0 and store.count("public") == 2
    assert search(store, "gst", ws=["w1"]) == []


def test_document_chunks_stay_in_their_workspace(store: HybridMemoryStore) -> None:
    [hit] = store.document_chunks(document_id="other", workspace_id="w1")
    assert (hit.chunk_id, hit.content, hit.metadata["workspace_id"]) == ("other#00000", "gst", "w1")
    assert store.document_chunks(document_id="other", workspace_id="public") == []
