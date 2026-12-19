"""The backend benchmark with fakes: no servers, no keys, no embedding models (except the one test
that runs Qdrant in process, as the contract suite does)."""

import json
from pathlib import Path
from typing import Any

import pytest

from eval import benchmark_backends as bb
from eval.schema import GoldenItem
from taxlens.config import settings
from taxlens.retrieval.base import ChunkRecord, chunk_id
from taxlens.retrieval.memory_store import InMemoryStore

ACT = "Income-tax Act, 2025"


def chunks() -> list[ChunkRecord]:
    def c(doc: str, n: int, section: str, vec: list[float]) -> ChunkRecord:
        return ChunkRecord(
            chunk_id(doc, n), "public", doc, f"section {section}", vec, "act", ACT, section
        )

    return [
        c("doc-a", 0, "392", [0.0, 1.0]),
        c("doc-a", 1, "393", [0.2, 0.8]),
        c("doc-b", 0, "80", [1.0, 0.0]),
    ]


def question(id_: str, text: str = "What is the TDS on salary under section 392?") -> GoldenItem:
    return GoldenItem.model_validate(
        {
            "id": id_,
            "category": "act_section",
            "difficulty": "easy",
            "question": text,
            "expected_answer": "x [392]",
            "must_include": [],
            "expected_sources": [{"act": ACT, "section": "392"}],
            "answerable": True,
        }
    )


class CountingStore(InMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.upserts = 0
        self.searches = 0

    def upsert(self, chunks: Any) -> None:
        self.upserts += 1
        super().upsert(chunks)

    def hybrid_search(self, **kwargs: Any) -> Any:
        self.searches += 1
        return super().hybrid_search(**kwargs)


def fake_builders(store: Any, events: list[str]) -> dict[str, Any]:
    def ok() -> bb.Backend:
        return bb.Backend(
            "fake", store, {"location": "memory"}, cleanup=lambda: events.append("cleanup")
        )

    def missing() -> bb.Backend:
        raise bb.Skipped("FAKE_KEY is not set")

    return {"fake": ok, "missing": missing}


VECTORS = {question("q000").question: [0.0, 1.0]}


def test_a_backend_is_indexed_scored_timed_and_cleaned_up() -> None:
    store, events = CountingStore(), list[str]()
    row = bb.bench(
        "fake",
        chunks(),
        [question("q001"), question("q002")],
        VECTORS,
        warmup=3,
        queries=10,
        builders=fake_builders(store, events),
    )
    assert row["status"] == "ok" and row["mode"] == "retrieval"
    assert store.upserts == 2  # one call per document, as seed_index does
    assert row["index"]["chunks"] == 3
    assert row["quality"]["metrics"]["hit@5"] == 1.0
    assert row["quality"]["metrics"]["retrieval_mrr"] == 1.0
    assert store.searches == 2 + 3 + 10  # the scored questions, the warm-up, the timed ones
    assert row["latency"]["queries"] == 10 and row["latency"]["p50_ms"] is not None
    assert row["host"]["cpus"]
    assert events == ["cleanup"]


def test_cleanup_runs_when_the_benchmark_fails() -> None:
    class Broken(CountingStore):
        def hybrid_search(self, **kwargs: Any) -> Any:
            raise RuntimeError("server went away")

    events: list[str] = []
    with pytest.raises(RuntimeError):
        bb.bench(
            "fake",
            chunks(),
            [question("q001")],
            VECTORS,
            warmup=1,
            queries=1,
            builders=fake_builders(Broken(), events),
        )
    assert events == ["cleanup"]


def test_an_unreachable_backend_is_recorded_as_skipped() -> None:
    row = bb.bench(
        "missing", chunks(), [question("q001")], VECTORS, builders=fake_builders(None, [])
    )
    assert row["status"] == "skipped" and row["reason"] == "FAKE_KEY is not set"
    assert "index" not in row


def test_searches_are_timed_one_by_one_after_the_warm_up() -> None:
    store = CountingStore()
    store.upsert(chunks())
    ticks = iter(range(0, 10_000, 1))  # each clock() call is 1 ms after the last

    def clock() -> float:
        return next(ticks) / 1000

    lat = bb.time_searches(store, ["a", "b"], {"a": [1.0, 0.0], "b": [0.0, 1.0]},
                           warmup=5, n=20, clock=clock)  # fmt: skip
    assert store.searches == 25
    assert lat["p50_ms"] == lat["p95_ms"] == lat["max_ms"] == 1.0
    assert lat["warmup"] == 5 and lat["queries"] == 20


def test_percentiles() -> None:
    assert bb.percentile([], 50) is None
    assert bb.percentile([3.0], 95) == 3.0
    values = [float(v) for v in range(1, 101)]
    assert bb.percentile(values, 50) == 50.5
    assert bb.percentile(values, 95) == 95.05


def report(rows: list[dict[str, Any]], chunks_: int = 1600) -> dict[str, Any]:
    return {
        "golden_version": "1",
        "subset": "ci",
        "corpus": {"chunks": chunks_, "documents": 11, "embedding": "bge"},
        "settings": {"k": 8, "hybrid_alpha": 0.5, "section_boost": True},
        "rows": rows,
    }


def ok_row(name: str, hit: float, p50: float) -> dict[str, Any]:
    return {
        "backend": name,
        "status": "ok",
        "quality": {"metrics": {"hit@5": hit, "retrieval_mrr": 0.5}},
        "latency": {"p50_ms": p50, "p95_ms": p50 * 2},
        "index": {"seconds": 12.34},
    }


def test_the_table_shows_the_recorded_numbers_in_backend_order() -> None:
    rows = [
        ok_row("oracle", 0.9, 10.0),
        {"backend": "pinecone", "status": "skipped", "reason": "no key"},
        ok_row("qdrant", 0.875, 4.25),
    ]
    lines = bb.table(report(rows)).splitlines()
    assert "index time (1,600 chunks)" in lines[0]
    assert lines[2] == "| pinecone | – | – | – | – | – | – | – |"
    assert lines[3] == "| qdrant | 0.875 | 0.500 | – | – | 4.2 | 8.5 | 12.3 s |"
    assert lines[4].startswith("| oracle | 0.900 |")


def test_merge_keeps_the_rows_not_rerun() -> None:
    old = report([ok_row("qdrant", 0.8, 1.0), ok_row("oracle", 0.9, 2.0)])
    new = report([ok_row("qdrant", 0.85, 1.5)])
    merged = bb.merge(old, new)
    assert [(r["backend"], r["quality"]["metrics"]["hit@5"]) for r in merged["rows"]] == [
        ("oracle", 0.9),
        ("qdrant", 0.85),
    ]
    with pytest.raises(SystemExit, match="corpus"):
        bb.merge(old, report([], chunks_=10))


def test_render_prints_a_saved_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "backends.json"
    path.write_text(json.dumps(report([ok_row("qdrant", 0.875, 4.25)])), encoding="utf-8")
    assert bb.main(["--render", str(path)]) == 0
    assert "| qdrant | 0.875 |" in capsys.readouterr().out


def test_main_writes_the_report_and_strict_fails_on_a_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = CountingStore()
    monkeypatch.setattr(bb, "load_subset", lambda _: [question("q001")])
    monkeypatch.setattr(bb, "load_corpus", lambda _: chunks())
    monkeypatch.setattr("taxlens.llm.embeddings.embed_query", lambda _: [0.0, 1.0])
    monkeypatch.setattr(bb, "bench", _bench_with(fake_builders(store, [])))
    out = tmp_path / "b.json"
    args = ["--backends", "qdrant", "pinecone", "--out", str(out), "--queries", "2"]
    assert bb.main([*args, "--warmup", "0"]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["corpus"] == {"chunks": 3, "documents": 2, "embedding": settings.embedding_model}
    assert [r["status"] for r in saved["rows"]] == ["ok", "skipped"]
    assert bb.main([*args, "--strict"]) == 1


def _bench_with(builders: dict[str, Any]) -> Any:
    """``bench`` with qdrant → the fake store and pinecone → skipped."""
    real = bb.bench
    names = {"qdrant": "fake", "pinecone": "missing"}

    def bench(name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        row = real(names[name], *args, builders=builders, **kwargs)
        return row | {"backend": name}

    return bench


def test_pinecone_is_skipped_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "pinecone_api_key", None)
    with pytest.raises(bb.Skipped, match="PINECONE_API_KEY"):
        bb.pinecone_backend()


def test_pinecone_writes_under_its_own_prefix_and_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    from taxlens.retrieval import pinecone_store

    deleted: list[str] = []

    class FakePinecone:
        def delete_namespace(self, workspace_id: str) -> None:
            deleted.append(pinecone_store.namespace_for(workspace_id))

    monkeypatch.setattr(settings, "pinecone_api_key", SecretStr("k"))
    monkeypatch.setattr(settings, "pinecone_namespace_prefix", "bench-123-1-")
    monkeypatch.setattr(pinecone_store.PineconeStore, "from_settings", lambda: FakePinecone())
    backend = bb.pinecone_backend()
    ns = pinecone_store.namespace_for("public")
    assert ns.startswith("bench-123-1-bench-") and ns.endswith("-public")
    backend.cleanup()
    assert deleted == [ns]
    assert settings.pinecone_namespace_prefix == "bench-123-1-"


def test_qdrant_in_process_end_to_end() -> None:
    pytest.importorskip("qdrant_client", reason="uv sync --extra extensions")
    items = [question("q001"), question("q002", "Which section covers TDS on salary? section 392")]
    vectors = {i.question: [0.0, 1.0] for i in items}
    dense = [[0.0, 1.0], [0.2, 0.8], [1.0, 0.0]]
    # The real store needs vectors of the configured size: pad the toy ones.
    pad = settings.embedding_dim - 2
    corpus = [
        ChunkRecord(**{**c.__dict__, "embedding": v + [0.0] * pad})
        for c, v in zip(chunks(), dense, strict=True)
    ]
    vectors = {q: v + [0.0] * pad for q, v in vectors.items()}
    row = bb.bench("qdrant-local", corpus, items, vectors, warmup=1, queries=3)
    assert row["status"] == "ok" and row["server"] == {"location": "in-process"}
    assert row["quality"]["metrics"]["hit@5"] == 1.0


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "doc", ["README.md", "docs/experiments/backends.md", "docs/09-extensions.md"]
)
def test_published_tables_are_the_committed_report(doc: str) -> None:
    """Every published number comes from eval/benchmarks/backends.json: re-render after a new run
    (uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json)."""
    report = json.loads((ROOT / "eval" / "benchmarks" / "backends.json").read_text("utf-8"))
    text = (ROOT / doc).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert bb.table(report) in text
