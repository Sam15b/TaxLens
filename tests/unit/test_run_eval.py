"""The eval runner with fakes: no keys, no network."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eval import run_eval
from eval.evaluators import hit_at_5, refusal_correct
from eval.schema import GoldenItem
from taxlens.agent.prompts import PROMPT_VERSION
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa


def item(id_: str, category: str = "act_section", **kw: Any) -> GoldenItem:
    base: dict[str, Any] = {
        "id": id_,
        "category": category,
        "difficulty": "easy",
        "question": "What is the TDS on professional fees?",
        "expected_answer": "10% [194J]",
        "must_include": [],
        "expected_sources": [{"act": "Income-tax Act, 1961", "section": "194J"}],
        "answerable": True,
    }
    return GoldenItem.model_validate(base | kw)


def test_with_retry_backs_off_on_rate_limits_only() -> None:
    waits: list[float] = []
    calls = iter([RuntimeError("429 Too Many Requests"), RuntimeError("RESOURCE_EXHAUSTED"), "ok"])

    def flaky() -> str:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert run_eval.with_retry(flaky, sleep=waits.append) == "ok"
    assert waits == [2.0, 4.0]
    with pytest.raises(ValueError):
        run_eval.with_retry(
            lambda: (_ for _ in ()).throw(ValueError("bad input")), sleep=waits.append
        )
    with pytest.raises(RuntimeError):
        run_eval.with_retry(
            lambda: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
            sleep=lambda _: None,
            retries=1,
        )


def test_score_item_survives_a_failing_target() -> None:
    def boom(_: GoldenItem) -> dict[str, Any]:
        raise RuntimeError("provider down")

    result = run_eval.score_item(item("q001"), boom, [hit_at_5, refusal_correct])
    assert result["error"] == "RuntimeError('provider down')"
    assert result["scores"] == {"hit@5": None, "refusal_accuracy": None}


def test_summary_and_markdown() -> None:
    results = [
        {
            "category": "a",
            "scores": {"hit@5": 1, "x": None},
            "latency_ms": 100,
            "tokens": 5,
            "error": None,
        },
        {
            "category": "a",
            "scores": {"hit@5": 0, "x": 0.5},
            "latency_ms": 300,
            "tokens": 7,
            "error": None,
        },
        {
            "category": "b",
            "scores": {"hit@5": None, "x": 1},
            "latency_ms": 200,
            "tokens": 0,
            "error": "e",
        },
    ]
    s = run_eval.summarise(results)
    assert s["metrics"] == {"hit@5": 0.5, "x": 0.75}
    assert s["by_category"]["a"] == {"n": 2, "hit@5": 0.5, "x": 0.5}
    assert s["by_category"]["b"] == {"n": 1, "hit@5": None, "x": 1.0}
    assert (s["n"], s["errors"], s["total_tokens"]) == (3, 1, 12)
    assert s["latency_p50_ms"] == 200 and 280 <= s["latency_p95_ms"] <= 300
    table = run_eval.markdown(s)
    assert "| hit@5 | 0.50 | 0.50 | – |" in table and "| n | 3 | 2 | 1 |" in table


def test_load_subset() -> None:
    assert len(run_eval.load_subset("all")) == 100
    ci = run_eval.load_subset("ci")
    assert 35 <= len(ci) <= 45
    with pytest.raises(SystemExit):
        run_eval.load_subset("nope")


@pytest.fixture
def store() -> FakeVectorStore:
    s = FakeVectorStore()
    s.upsert(corpus_chunks())
    return s


def test_retrieval_only_run(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore, tmp_path: Path
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel())
    monkeypatch.setattr(run_eval, "load_subset", lambda _: [item("q001"), item("q002")])
    out = tmp_path / "r.json"
    assert run_eval.main(["--retrieval-only", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["meta"]["mode"] == "retrieval-only" and report["meta"]["model"] is None
    assert report["summary"]["metrics"] == {"hit@5": 1.0, "retrieval_mrr": 1.0}  # 194J ranks 1st
    assert report["items"][0]["top_hits"][0]["section"] == "194J"


def test_full_run_with_fakes(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore, tmp_path: Path
) -> None:
    llm = ScriptedChatModel("TDS is 10% on professional fees [S1].")
    wire_qa(monkeypatch, store, llm)
    monkeypatch.setattr(run_eval, "load_subset", lambda _: [item("q001", must_include=["10%"])])
    out = tmp_path / "r.json"
    assert run_eval.main(["--no-judge", "--out", str(out), "--concurrency", "1"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    metrics = report["summary"]["metrics"]
    assert metrics["hit@5"] == 1.0 and metrics["citation_precision"] == 1.0
    assert metrics["citation_validity"] == 1 and metrics["must_include_rate"] == 1
    assert metrics["refusal_accuracy"] == 1 and metrics["calc_exact"] is None
    assert report["items"][0]["route"] == "qa" and report["meta"]["judge"] is None


def test_claude_judge_scores_the_answers(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore, tmp_path: Path
) -> None:
    class FakeClaude:
        def __init__(self, model: str) -> None:
            self.model = model

        def invoke(self, prompt: str) -> str:
            assert "10% on professional fees" in prompt
            return '{"score": 0.5, "reason": "no threshold"}'

    wire_qa(monkeypatch, store, ScriptedChatModel("TDS is 10% on professional fees [S1]."))
    monkeypatch.setattr(run_eval, "load_subset", lambda _: [item("q001")])
    monkeypatch.setattr(run_eval.evaluator_module, "get_judge", None)  # restored after the test
    monkeypatch.setattr(run_eval.claude_code, "ClaudeCodeJudge", FakeClaude)
    out = tmp_path / "r.json"
    assert run_eval.main(["--claude-judge", "--out", str(out), "--concurrency", "1"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["metrics"]["answer_correctness"] == 0.5
    assert report["meta"]["judge"] == "claude-sonnet-5-6"


class FakeExperiment(list[dict[str, Any]]):
    experiment_name = "k8-alpha05-1a2b"
    url = "https://smith.langchain.com/o/x/datasets/y/compare?selectedSessions=z"


def test_langsmith_experiment_with_a_fake_evaluate(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore, tmp_path: Path
) -> None:
    """evaluate() runs each example's inputs through the target and every evaluator against the
    example's outputs (the golden row); the rows come back as the local results JSON."""
    import langsmith

    # One scripted reply: the second question's generate call fails (an errored run).
    wire_qa(monkeypatch, store, ScriptedChatModel("TDS is 10% on professional fees [S1]."))
    golden = [item("q001", must_include=["10%"]), item("q002", must_include=["10%"])]
    monkeypatch.setattr(run_eval, "load_subset", lambda _: golden)
    monkeypatch.setattr(run_eval, "langsmith_client", lambda: "client")
    calls: dict[str, Any] = {}

    def fake_evaluate(target: Any, /, **kw: Any) -> FakeExperiment:
        calls.update(kw)
        rows = FakeExperiment()
        start = datetime(2026, 11, 28, tzinfo=UTC)
        for g in golden:
            example = SimpleNamespace(inputs={"question": g.question}, outputs=g.model_dump())
            try:
                outputs, error = target(example.inputs), None
            except Exception as exc:  # LangSmith records the error on the run
                outputs, error = None, repr(exc)
            results = [
                SimpleNamespace(**fn(outputs, example.outputs), comment=None)
                for fn in kw["evaluators"]
                if outputs is not None
            ]
            run = SimpleNamespace(
                outputs=outputs,
                error=error,
                start_time=start,
                end_time=start + timedelta(milliseconds=250),
            )
            rows.append(
                {"run": run, "example": example, "evaluation_results": {"results": results}}
            )
        return rows

    monkeypatch.setattr(langsmith, "evaluate", fake_evaluate)
    out = tmp_path / "r.json"
    argv = ["--subset", "ci", "--no-judge", "--langsmith", "--experiment", "k8-alpha05"]
    assert run_eval.main([*argv, "--out", str(out), "--concurrency", "1"]) == 0

    assert calls["data"] == "taxlens-golden-ci" and calls["experiment_prefix"] == "k8-alpha05"
    assert calls["client"] == "client" and calls["max_concurrency"] == 1
    md = calls["metadata"]
    assert md["prompt_version"] == PROMPT_VERSION and md["k"] and md["model"]
    assert "hybrid_alpha" in md and md["golden_version"] == "v1"

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["meta"]["experiment"] == "k8-alpha05-1a2b"
    assert report["meta"]["url"].startswith("https://smith.langchain.com/")
    first, second = report["items"]
    assert first["id"] == "q001" and first["scores"]["hit@5"] == 1 and first["latency_ms"] == 250
    assert first["error"] is None and first["route"] == "qa"
    assert second["id"] == "q002" and "IndexError" in second["error"] and second["scores"] == {}
    summary = report["summary"]
    assert summary["n"] == 2 and summary["errors"] == 1 and summary["metrics"]["hit@5"] == 1.0


def test_from_langsmith_row_blanks_scores_of_a_failed_run() -> None:
    run = SimpleNamespace(outputs=None, error="boom", start_time=None, end_time=None)
    example = SimpleNamespace(outputs={"id": "q009", "category": "calc", "question": "?"})
    res = SimpleNamespace(key="calc_exact", score=0, comment=None)
    row = {"run": run, "example": example, "evaluation_results": {"results": [res]}}
    got = run_eval.from_langsmith_row(row)
    assert got["id"] == "q009" and got["error"] == "boom"
    assert got["scores"] == {"calc_exact": None} and got["latency_ms"] == 0


def test_local_index_is_built_once_then_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.seed_index as seed_index

    calls: list[Path] = []

    def fake_seed(repo: Any, store: Any, folder: Path, **_: Any) -> dict[str, int]:
        calls.append(folder)
        store.upsert(corpus_chunks())
        return {"x": 3}

    monkeypatch.setattr(seed_index, "seed", fake_seed)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.pdf").write_bytes(b"%PDF-1.7 fake")
    cache = tmp_path / "idx.json"
    first = run_eval.build_local_index(raw, cache)
    second = run_eval.build_local_index(raw, cache)
    assert first.count("public") == second.count("public") == 3 and len(calls) == 1
    (raw / "a.pdf").write_bytes(b"%PDF-1.7 changed")
    run_eval.build_local_index(raw, cache)
    assert len(calls) == 2  # a changed PDF invalidates the cache
    assert not cache.with_suffix(".db").exists()


def test_with_retry_sees_a_rate_limit_behind_our_own_error() -> None:
    calls: list[int] = []

    def wrapped() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("unavailable right now") from RuntimeError("429 quota")
        return "ok"

    assert run_eval.with_retry(wrapped, sleep=lambda _: None) == "ok"


def test_a_failing_judge_is_an_error_not_a_crash() -> None:
    def answer_correctness(outputs: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("judge down")

    def target(_: Any) -> dict[str, Any]:
        return {"answer": "x", "route": "qa", "citations": [], "hits": []}

    result = run_eval.score_item(item("q001"), target, [answer_correctness, refusal_correct])
    assert "judge down" in result["error"]  # counts towards the gate's max_error_rate
    assert result["scores"]["answer_correctness"] is None
    assert result["scores"]["refusal_accuracy"] is not None  # the others still score


def test_with_retry_gives_up_at_once_on_a_daily_limit() -> None:
    waits: list[float] = []

    def spent() -> None:
        raise RuntimeError("429 Rate limit reached on requests per day (RPD): Limit 100, Used 100")

    with pytest.raises(RuntimeError):
        run_eval.with_retry(spent, sleep=waits.append)
    assert waits == []
