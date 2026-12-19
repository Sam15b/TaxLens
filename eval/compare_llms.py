"""E6: three answer models on the same questions, the same retrieved chunks and the same judge.

    docker compose --profile local-llm up -d ollama            # the local model, first
    docker compose exec ollama ollama pull llama3.1:8b
    uv run python -m eval.compare_llms                         # Gemini, Groq-Llama, Ollama-Llama
    uv run python -m eval.compare_llms --local                 # retrieval without Pinecone
    uv run python -m eval.compare_llms --models groq:llama-3.3-70b-versatile ollama:llama3.1:8b
    uv run python -m eval.compare_llms --render eval/benchmarks/llms.json

Every candidate (``provider:model``) answers the subset through the whole answer graph: router,
retrieval, generation with the citation check, calculator. What's held equal:

- **Retrieval**: every search goes through one shared cache, filled before the first candidate
  runs, so each model gets exactly the same chunks, and no model's latency includes the search.
  ``--local`` searches the CI corpus in Qdrant's in-process mode (the cached BGE vectors in
  var/local-index.json, no key); otherwise the configured ``VECTOR_BACKEND``.
- **No fallback**: ``LLM_FALLBACK_PROVIDER`` is off, so a rate-limited Gemini call fails instead
  of being answered by Groq. Rate-limited calls are retried with backoff (run_eval.with_retry),
  which shows up as latency, so run one question at a time (the default).
- **The judge**: one model for all, from a family none of the candidates belongs to
  (``--judge``; a candidate as its own judge is refused, since judges favour their own answers).

Recorded per model: answer correctness (the judge), citation validity and precision, must-include
rate, refusal accuracy, calculator exact match, latency p50/p95 per question and tokens. A model
that can't run here (no key, Ollama not up or the model not pulled) is recorded as skipped;
``--strict`` makes that an error. Output: ``eval/benchmarks/llms.json`` and a markdown table.
Free tiers: one run is about 41 questions × (router + answer + judge) calls per model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.benchmark_backends import DEFAULT_RAW, host, load_corpus, qdrant_local_backend
from eval.evaluators import DETERMINISTIC, answer_correctness
from eval.experiments import overrides
from eval.run_eval import ROOT, graph_target, load_subset, run, summarise
from eval.schema import GOLDEN_VERSION, GoldenItem
from taxlens.config import settings
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

OUT = ROOT / "eval" / "benchmarks" / "llms.json"
CANDIDATES = (
    "gemini:gemini-2.5-flash",  # the app's default answer model
    "groq:llama-3.3-70b-versatile",  # the app's fallback
    "ollama:llama3.1:8b",  # local: nothing leaves the machine
)
# Neither Gemini nor Llama, so no candidate is judged by its own family. Free on Groq; check it
# is still on Groq's model list before a run.
JUDGE = "groq:openai/gpt-oss-120b"
PROVIDERS = ("gemini", "groq", "ollama")
METRICS = (
    "answer_correctness",
    "citation_validity",
    "citation_precision",
    "must_include_rate",
    "refusal_accuracy",
    "calc_exact",
)


def parse_model(spec: str) -> tuple[str, str]:
    """``provider:model``; the model may contain colons itself (``ollama:llama3.1:8b``)."""
    provider, sep, model = spec.partition(":")
    if not sep or not model or provider not in PROVIDERS:
        raise SystemExit(f"--models/--judge take provider:model with a provider in {PROVIDERS}")
    return provider, model


def unavailable(provider: str, model: str, *, get: Callable[..., Any] | None = None) -> str | None:
    """Why ``provider:model`` can't answer here, or None when it can."""
    if provider == "gemini" and settings.google_api_key is None:
        return "GOOGLE_API_KEY is not set"
    if provider == "groq" and settings.groq_api_key is None:
        return "GROQ_API_KEY is not set"
    if provider == "ollama":
        import httpx

        hint = f"docker compose --profile local-llm up -d ollama; ollama pull {model}"
        try:
            r = (get or httpx.get)(f"{settings.ollama_base_url}/api/tags", timeout=5)
            r.raise_for_status()
        except Exception as exc:
            return (
                f"Ollama not reachable at {settings.ollama_base_url} ({type(exc).__name__}): {hint}"
            )
        pulled = {m.get("name") for m in r.json().get("models", [])}
        if model not in pulled and f"{model}:latest" not in pulled:
            return f"{model} is not pulled: {hint}"
    return None


class SharedRetrieval:
    """A store whose searches are answered from a cache: the same question, workspaces, k and
    filters always get the same chunks, whichever model asks."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.cache: dict[tuple[Any, ...], Any] = {}
        self.hits = self.misses = 0

    def hybrid_search(self, **kwargs: Any) -> Any:
        key = (
            kwargs["query_text"],
            tuple(kwargs["workspace_ids"]),
            kwargs.get("k", 8),
            repr(kwargs.get("filters")),
        )
        if key in self.cache:
            self.hits += 1
        else:
            self.misses += 1
            self.cache[key] = self.store.hybrid_search(**kwargs)
        return self.cache[key]

    def __getattr__(self, name: str) -> Any:  # document_chunks etc. go straight to the store
        return getattr(self.store, name)


@contextmanager
def answering_with(store: Any) -> Iterator[None]:
    from taxlens.agent.nodes import qa

    original = qa.get_store
    qa.get_store = lambda: store
    try:
        yield
    finally:
        qa.get_store = original


def prefetch(shared: SharedRetrieval, items: Sequence[GoldenItem]) -> None:
    """Fill the cache with each question's search, as the graph will ask it (masked)."""
    from taxlens.agent.nodes import qa
    from taxlens.security.pii import get_masker
    from taxlens.security.text import strip_invisible

    masker = get_masker()
    with answering_with(shared):
        for item in items:
            masked = masker.mask(strip_invisible(item.question)).text
            qa.retrieve({"masked_question": masked, "workspace_ids": [PUBLIC_WORKSPACE_ID]})


def compare_one(
    spec: str,
    items: list[GoldenItem],
    shared: SharedRetrieval,
    *,
    judge: str | None,
    evaluators: list[Callable[..., dict[str, Any]]],
    concurrency: int = 1,
    target: Callable[[GoldenItem], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    provider, model = parse_model(spec)
    row: dict[str, Any] = {"model": spec, "provider": provider, "host": host()}
    if reason := unavailable(provider, model):
        print(f"{spec}: skipped ({reason})", file=sys.stderr)
        return row | {"status": "skipped", "reason": reason}
    judge_provider, judge_model = parse_model(judge) if judge else (None, None)
    values: dict[str, Any] = {
        "llm_provider": provider,
        "llm_model": model,
        "llm_fallback_provider": None,
    }
    if judge:
        values |= {"judge_provider": judge_provider, "judge_model": judge_model}
    print(f"{spec}: answering {len(items)} questions ...", file=sys.stderr)
    started = time.monotonic()
    with overrides(**values), answering_with(shared):
        results = run(items, target or graph_target, evaluators, concurrency)
    s = summarise(results)
    answered = s["n"] - s["errors"]
    return row | {
        "status": "ok",
        "metrics": {k: s["metrics"].get(k) for k in METRICS},
        "by_category": s["by_category"],
        "errors": s["errors"],
        "latency_p50_ms": s["latency_p50_ms"],
        "latency_p95_ms": s["latency_p95_ms"],
        "total_tokens": s["total_tokens"],
        "tokens_per_question": round(s["total_tokens"] / answered) if answered else None,
        "seconds": round(time.monotonic() - started, 1),
    }


# ── the report ───────────────────────────────────────────────────────────────


def _fmt(v: Any) -> str:
    return "–" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def _seconds(ms: Any) -> str:
    return "–" if ms is None else f"{ms / 1000:.1f}"


def table(report: dict[str, Any]) -> str:
    head = [
        "Model",
        "answer correctness",
        "citation validity",
        "citation precision",
        "must-include",
        "refusal accuracy",
        "calc exact",
        "p50 s",
        "p95 s",
        "tokens / question",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for row in report["rows"]:
        if row["status"] != "ok":
            lines.append(f"| {row['model']} | " + " | ".join(["–"] * (len(head) - 1)) + " |")
            continue
        cells = [_fmt(row["metrics"].get(k)) for k in METRICS]
        cells += [_seconds(row["latency_p50_ms"]), _seconds(row["latency_p95_ms"])]
        cells.append(_fmt(row["tokens_per_question"]))
        lines.append(f"| {row['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E6: compare answer models on the golden set.")
    p.add_argument("--models", nargs="+", default=list(CANDIDATES), help="provider:model ...")
    p.add_argument("--judge", default=JUDGE, help="provider:model of the one judge")
    p.add_argument("--no-judge", action="store_true", help="skip answer correctness")
    p.add_argument("--subset", default="ci", help="a subset in eval/subsets.yaml, or all")
    p.add_argument("--local", action="store_true", help="Qdrant in process on the CI corpus")
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="the corpus PDFs for --local")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--strict", action="store_true", help="fail when a model is skipped")
    p.add_argument("--render", type=Path, metavar="JSON", help="print a report's table and exit")
    a = p.parse_args(argv)
    if a.render:
        print(table(json.loads(a.render.read_text(encoding="utf-8"))))
        return 0

    models = list(dict.fromkeys(a.models))
    for spec in models:
        parse_model(spec)
    judge = None if a.no_judge else a.judge
    if judge:
        jp, jm = parse_model(judge)
        if judge in models:
            raise SystemExit(f"{judge} can't judge itself: pick another --judge")
        if reason := unavailable(jp, jm):
            raise SystemExit(f"the judge {judge} can't run: {reason} (or pass --no-judge)")

    items = load_subset(a.subset)
    if a.local:
        backend = qdrant_local_backend()
        backend.store.upsert(load_corpus(a.raw))
        store, store_name = backend.store, "qdrant-local (CI corpus)"
    else:
        from taxlens.retrieval.factory import get_vector_store

        store, store_name = get_vector_store(), settings.vector_backend
    shared = SharedRetrieval(store)
    print(f"retrieving {len(items)} questions once from {store_name} ...", file=sys.stderr)
    prefetch(shared, items)
    prefetch_misses = shared.misses
    evaluators = [*DETERMINISTIC, *([answer_correctness] if judge else [])]
    rows = [
        compare_one(
            spec, items, shared, judge=judge, evaluators=evaluators, concurrency=a.concurrency
        )
        for spec in models
    ]
    report = {
        "experiment": "E6",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "golden_version": GOLDEN_VERSION,
        "subset": a.subset,
        "questions": len(items),
        "judge": judge,
        "retrieval": {
            "store": store_name,
            "k": settings.retrieval_k,
            "prefetched": len(shared.cache),
            "cache_hits": shared.hits,
            # Searches no prefetch covered (e.g. a question the masker changed differently):
            # 0 means every model saw exactly the same chunks.
            "misses_after_prefetch": shared.misses - prefetch_misses,
        },
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(table(report))
    print(f"\nwrote {a.out}")
    skipped = [r["model"] for r in rows if r["status"] != "ok"]
    if skipped and a.strict:
        print(f"skipped: {', '.join(skipped)} (--strict)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
