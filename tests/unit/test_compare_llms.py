"""E6, the LLM comparison, with fake models and a fake store: no keys, no Ollama."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from eval import compare_llms as cl
from eval.evaluators import DETERMINISTIC
from eval.schema import GoldenItem
from taxlens.config import settings
from taxlens.retrieval.base import ChunkRecord, chunk_id
from taxlens.retrieval.memory_store import InMemoryStore

ACT = "Income-tax Act, 2025"


def question(id_: str) -> GoldenItem:
    return GoldenItem.model_validate(
        {
            "id": id_,
            "category": "act_section",
            "difficulty": "easy",
            "question": "What is the TDS on salary?",
            "expected_answer": "TDS on salary is under section 392 [392]",
            "must_include": ["392"],
            "expected_sources": [{"act": ACT, "section": "392"}],
            "answerable": True,
        }
    )


class Response:
    def __init__(self, models: list[str]) -> None:
        self.models = models

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return {"models": [{"name": m} for m in self.models]}


def test_parse_model_keeps_colons_in_the_model_name() -> None:
    assert cl.parse_model("ollama:llama3.1:8b") == ("ollama", "llama3.1:8b")
    assert cl.parse_model("groq:openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")
    for bad in ("gemini", "openai:gpt-5", "groq:"):
        with pytest.raises(SystemExit):
            cl.parse_model(bad)


def test_the_judge_is_none_of_the_candidates_families() -> None:
    judge = cl.parse_model(cl.JUDGE)[1]
    assert all(cl.parse_model(c)[1] != judge for c in cl.CANDIDATES)
    assert not any(family in judge for family in ("gemini", "gpt-oss", "llama"))


def test_a_missing_key_or_model_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "google_api_key", None)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("k"))
    assert cl.unavailable("gemini", "gemini-2.5-flash") == "GOOGLE_API_KEY is not set"
    assert cl.unavailable("groq", "llama-3.3-70b-versatile") is None

    def down(url: str, timeout: float) -> Any:
        raise ConnectionError("refused")

    reason = cl.unavailable("ollama", "llama3.1:8b", get=down)
    assert reason and "not reachable" in reason and "ollama pull llama3.1:8b" in reason
    reason = cl.unavailable("ollama", "llama3.1:8b", get=lambda *a, **k: Response(["qwen3:4b"]))
    assert reason and reason.startswith("llama3.1:8b is not pulled")
    pulled = Response(["llama3.1:8b"])
    assert cl.unavailable("ollama", "llama3.1:8b", get=lambda *a, **k: pulled) is None
    assert cl.unavailable("ollama", "phi4", get=lambda *a, **k: Response(["phi4:latest"])) is None


class CountingStore(InMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.upsert(
            [ChunkRecord(chunk_id("d", 0), "public", "d", "s392", [0.0, 1.0], "act", ACT, "392")]
        )

    def hybrid_search(self, **kwargs: Any) -> Any:
        self.calls += 1
        return super().hybrid_search(**kwargs)


def search(shared: cl.SharedRetrieval, k: int = 8) -> Any:
    return shared.hybrid_search(
        query_text="q", query_vector=[0.0, 1.0], workspace_ids=["public"], k=k
    )


def test_every_model_gets_the_same_chunks_from_one_search() -> None:
    store = CountingStore()
    shared = cl.SharedRetrieval(store)
    first, again = search(shared), search(shared)
    assert first is again and store.calls == 1
    search(shared, k=4)  # a different search is a different entry
    assert (shared.hits, shared.misses, store.calls) == (1, 2, 2)
    assert shared.count("public") == 1  # everything else goes to the store


def fake_target(seen: list[tuple[str, Any]]) -> Any:
    """Answers as the configured model would: right for llama, wrong for anything else."""

    def target(item: GoldenItem) -> dict[str, Any]:
        seen.append((settings.llm_model, settings.llm_fallback_provider))
        right = "llama" in settings.llm_model
        hit = {"chunk_id": "d#00000", "act": ACT, "section": "392"}
        return {
            "answer": "Section 392 [S1]" if right else "No idea [S1]",
            "route": "qa",
            "citations": [{"marker": "S1", "act": ACT, "section": "392"}] if right else [],
            "hits": [hit],
            "tokens": 100,
        }

    return target


def test_one_model_runs_without_its_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("k"))
    monkeypatch.setattr(settings, "llm_fallback_provider", "groq")
    seen: list[tuple[str, Any]] = []
    row = cl.compare_one(
        "groq:llama-3.3-70b-versatile",
        [question("q001"), question("q002")],
        cl.SharedRetrieval(CountingStore()),
        judge=None,
        evaluators=list(DETERMINISTIC),
        target=fake_target(seen),
    )
    assert seen == [("llama-3.3-70b-versatile", None)] * 2  # no silent fallback to another model
    assert settings.llm_fallback_provider == "groq"  # and restored afterwards
    assert row["status"] == "ok" and row["errors"] == 0
    assert row["metrics"]["must_include_rate"] == 1.0
    assert row["metrics"]["citation_validity"] == 1
    assert row["metrics"]["answer_correctness"] is None  # no judge
    assert row["total_tokens"] == 200 and row["tokens_per_question"] == 100


def test_a_model_that_cant_run_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "google_api_key", None)
    row = cl.compare_one(
        "gemini:gemini-2.5-flash",
        [question("q001")],
        cl.SharedRetrieval(CountingStore()),
        judge=None,
        evaluators=[],
        target=lambda _: pytest.fail("must not run"),
    )
    assert row["status"] == "skipped" and row["reason"] == "GOOGLE_API_KEY is not set"


def test_a_candidate_cant_judge_itself() -> None:
    with pytest.raises(SystemExit, match="judge itself"):
        model = "groq:llama-3.3-70b-versatile"
        cl.main(["--models", model, "--judge", model])


def test_the_judge_must_be_able_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", None)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        cl.main(["--models", "ollama:llama3.1:8b"])


def test_main_writes_the_report_and_a_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from taxlens.retrieval import factory

    store = CountingStore()
    monkeypatch.setattr(settings, "google_api_key", None)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("k"))
    monkeypatch.setattr(factory, "get_vector_store", lambda: store)
    monkeypatch.setattr(cl, "load_subset", lambda _: [question("q001")])
    monkeypatch.setattr(cl, "graph_target", fake_target([]))

    def prefetch(shared: cl.SharedRetrieval, items: list[GoldenItem]) -> None:
        search(shared)

    monkeypatch.setattr(cl, "prefetch", prefetch)
    out = tmp_path / "llms.json"
    models = ["gemini:gemini-2.5-flash", "groq:llama-3.3-70b-versatile"]
    args = ["--models", *models, "--no-judge", "--out", str(out)]
    assert cl.main(args) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["judge"] is None and report["retrieval"]["prefetched"] == 1
    assert report["retrieval"]["misses_after_prefetch"] == 0
    assert [r["status"] for r in report["rows"]] == ["skipped", "ok"]
    table = capsys.readouterr().out
    assert "| gemini:gemini-2.5-flash | – | – |" in table
    assert "| groq:llama-3.3-70b-versatile | – | 1.00 |" in table
    assert cl.main([*args, "--strict"]) == 1
    assert cl.main(["--render", str(out)]) == 0
