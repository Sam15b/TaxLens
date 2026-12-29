"""The experiment runner with fakes: no keys, no network, no embedding models."""

import json
from pathlib import Path
from typing import Any

import pytest

from eval import experiments as ex
from eval.schema import GoldenItem
from taxlens.agent.nodes import qa
from taxlens.config import settings
from taxlens.retrieval import rerank
from taxlens.retrieval.base import ChunkRecord, chunk_id
from taxlens.retrieval.hybrid_memory_store import HybridMemoryStore

BASE = ex.Variant(name="base", alpha=0.5)
ACT = "Income-tax Act, 1961"


def sparse(texts: Any) -> list[dict[str, list[Any]]]:
    out = []
    for t in texts:
        ids = [1] if "194J" in t else []
        out.append({"indices": ids, "values": [1.0] * len(ids)})
    return out


def corpus() -> HybridMemoryStore:
    s = HybridMemoryStore(sparse_encoder=sparse)
    s.upsert(
        [
            ChunkRecord(
                chunk_id("right", 0), "public", "right", "194J", [0.0, 1.0], "act", ACT, "194J"
            ),
            ChunkRecord(
                chunk_id("wrong", 0), "public", "wrong", "other", [1.0, 0.0], "act", ACT, "80C"
            ),
        ]
    )
    return s


def question(id_: str) -> GoldenItem:
    return GoldenItem.model_validate(
        {
            "id": id_,
            "category": "act_section",
            "difficulty": "easy",
            "question": "What is the TDS on professional fees? 194J",
            "expected_answer": "10% [194J]",
            "must_include": [],
            "expected_sources": [{"act": ACT, "section": "194J"}],
            "answerable": True,
        }
    )


def test_variants_cover_the_plan() -> None:
    assert [v.alpha for v in ex.variants("E1", BASE)] == [1.0, 0.7, 0.5, 0.3, 0.0]
    assert not any(v.section_boost for v in ex.variants("E1b", BASE))
    e2 = ex.variants("E2", BASE)
    assert [(v.chunk_size, v.chunk_overlap, v.corpus) for v in e2] == [
        (256, 32, "c256"),
        (512, 64, "c512"),
        (1024, 128, "c1024"),
    ]
    assert [v.corpus for v in ex.variants("E3", BASE)] == ["c512", "c512-nohdr"]
    assert [v.k for v in ex.variants("E4", BASE)] == [4, 8, 12]
    with pytest.raises(SystemExit):
        ex.variants("E9", BASE)


def test_e8_reranks_and_reports_latency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models: list[str] = []

    def scores(_: str, texts: Any) -> list[float]:
        models.append(settings.rerank_local_model)
        return [float("194J" in t) for t in texts]

    monkeypatch.setattr(rerank, "local_scores", scores)
    monkeypatch.setattr(settings, "pinecone_api_key", None)
    monkeypatch.setattr(qa, "get_query_vector", lambda _: [1.0, 0.0])
    monkeypatch.setattr(ex, "OUT", tmp_path)
    monkeypatch.setattr(ex, "load_subset", lambda _: [question("q001")])
    monkeypatch.setattr(ex, "local_store", lambda v, raw: corpus())
    assert ex.main(["E8", "--alpha", "1.0"]) == 0
    out = capsys.readouterr().out
    assert models == [ex.MINILM, ex.BGE_V2_M3]
    assert "p50 ms" in out and "| E8-minilm | 1.00 | 1.00 |" in out and "warm-up" not in out
    assert settings.rerank == "none"


def test_a_failing_reranker_stops_the_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> list[float]:
        raise RuntimeError("no such model")

    monkeypatch.setattr(rerank, "local_scores", broken)
    monkeypatch.setattr(qa, "get_query_vector", lambda _: [1.0, 0.0])
    variant = ex.replace(BASE, rerank="local")
    with pytest.raises(SystemExit, match="no such model"):
        ex.run_variant(variant, corpus(), [question("q001")])


def test_overrides_restore_settings() -> None:
    before = settings.chunk_size
    with ex.overrides(chunk_size=256):
        assert settings.chunk_size == 256
    assert settings.chunk_size == before


def test_pinecone_prefix_keeps_the_default_corpus_in_public() -> None:
    assert ex.pinecone_prefix(BASE) == ""
    assert ex.pinecone_prefix(ex.variants("E2", BASE)[0]) == "exp-c256-"
    assert ex.pinecone_prefix(ex.variants("E3", BASE)[1]) == "exp-c512-nohdr-"


def test_alpha_changes_the_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qa, "get_query_vector", lambda _: [1.0, 0.0])
    store, items = corpus(), [question("q001")]
    dense = ex.run_variant(ex.replace(BASE, name="d", alpha=1.0, section_boost=False), store, items)
    keyword = ex.run_variant(ex.replace(BASE, name="s", alpha=0.0), store, items)
    assert dense["summary"]["metrics"]["retrieval_mrr"] == 0.5
    assert keyword["summary"]["metrics"]["retrieval_mrr"] == 1.0
    assert dense["summary"]["metrics"]["hit@k"] == 1


def test_main_writes_a_report_and_a_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(qa, "get_query_vector", lambda _: [1.0, 0.0])
    monkeypatch.setattr(ex, "OUT", tmp_path)
    monkeypatch.setattr(ex, "load_subset", lambda _: [question("q001"), question("q002")])
    built: list[str] = []

    def fake_local_store(v: ex.Variant, raw: Path) -> HybridMemoryStore:
        built.append(v.corpus)
        return corpus()

    monkeypatch.setattr(ex, "local_store", fake_local_store)
    assert ex.main(["E1", "E4"]) == 0
    assert built == ["c512", "c512"]  # one index per experiment, shared by its variants
    report = json.loads((tmp_path / "E1-local-all.json").read_text(encoding="utf-8"))
    assert [r["variant"]["name"] for r in report["rows"]][0] == "E1-a1.0"
    out = capsys.readouterr().out
    assert "| E1-a0.0 | 1.00 | 1.00 | 1.00 | 1.00 |" in out and "| E4-k4 |" in out


def test_local_backend_refuses_llm_modes() -> None:
    with pytest.raises(SystemExit):
        ex.main(["E1", "--full"])


def test_local_store_is_cached_per_corpus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[int] = []

    def fake_seed(store: Any, raw: Path, db: Path) -> dict[str, int]:
        seen.append(settings.chunk_size)
        store.encode = sparse
        store.upsert(corpus().records)
        return {"x": 2}

    monkeypatch.setattr(ex, "seed_throwaway", fake_seed)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.pdf").write_bytes(b"%PDF fake")
    small = ex.variants("E2", BASE)[0]
    first = ex.local_store(small, raw, tmp_path)
    second = ex.local_store(small, raw, tmp_path)
    assert len(first.records) == len(second.records) == 2
    assert seen == [256]  # embedded with the variant's chunk size, then read from the cache
    assert (tmp_path / "index-c256.json").is_file()
