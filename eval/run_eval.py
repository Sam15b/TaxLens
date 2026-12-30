"""Run the golden set through TaxLens and score it.

    uv run python -m eval.run_eval --subset ci                     # graph + Pinecone + LLM judge
    uv run python -m eval.run_eval --subset all --out eval/results.json
    uv run python -m eval.run_eval --local-index --retrieval-only  # offline: no keys needed
    uv run python -m eval.run_eval --subset ci --langsmith --experiment k8-alpha05

Modes:
- default: the full answer graph (router, retrieval, generation, calc) per question, scored by the
  deterministic evaluators and the LLM judge (``--no-judge`` skips the judge).
- ``--retrieval-only``: only the retrieval step, scored by hit@5 and MRR (no LLM calls).
- ``--local-index``: search an in-memory dense index built from ``data/raw`` (cached in
  ``var/``) instead of Pinecone. It has no sparse side, so it is a dense-only baseline.
- ``--langsmith --experiment <name>``: run as a LangSmith experiment on the dataset
  ``taxlens-golden-<subset>`` (upload it first: scripts/upload_golden_to_langsmith.py), with the
  model, k, alpha and prompt version as experiment metadata. The per-example scores land in
  LangSmith, and the same results JSON is written locally, so check_thresholds.py gates either.
  Every example is a trace against the free Developer plan's monthly allowance: use
  ``--subset ci`` for experiments and leave full runs to the nightly job.

Free tiers: two questions run at a time, calls are spaced out to stay under each provider's
requests per minute (``--gemini-rpm``, ``--groq-rpm``; the wait counts in the latency), and calls
that still hit a rate limit (429) are retried with exponential backoff.

Output: per-item results plus a summary (mean per metric, per category, latency p50/p95, total
tokens), written as JSON and printed as a markdown table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from eval import claude_code
from eval import evaluators as evaluator_module
from eval.evaluators import (
    DETERMINISTIC,
    KEYS,
    answer_correctness,
    hit_at_5,
    retrieval_mrr,
)
from eval.schema import GOLDEN_VERSION, GoldenItem
from eval.validate_golden import GOLDEN, SUBSETS, load_golden
from taxlens.agent.prompts import PROMPT_VERSION
from taxlens.config import settings
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

ROOT = Path(__file__).resolve().parents[1]
LOCAL_INDEX = ROOT / "var" / "local-index.json"
CONCURRENCY = 2
MAX_RETRIES = 4
BACKOFF_SECONDS = 2.0
GEMINI_RPM = 14  # under the free plans' limits (December 2026: about 15, and 10 for gpt-oss)
GROQ_RPM = 8
_DAILY = re.compile(r"per.?day|\bRPD\b|\bTPD\b", re.I)  # waiting a minute doesn't help
_RATE_LIMITED = re.compile(r"429|rate.?limit|resource.?exhausted|quota|too many requests", re.I)

Target = Callable[[GoldenItem], dict[str, Any]]


# ── dataset ──────────────────────────────────────────────────────────────────


def load_subset(name: str) -> list[GoldenItem]:
    items, problems = load_golden(GOLDEN)
    if problems:
        raise SystemExit("golden set is invalid; run: python -m eval.validate_golden")
    if name == "all":
        return items
    ids = set((yaml.safe_load(SUBSETS.read_text(encoding="utf-8")) or {}).get(name) or [])
    if not ids:
        raise SystemExit(f"no subset {name!r} in {SUBSETS}")
    return [i for i in items if i.id in ids]


# ── retries ──────────────────────────────────────────────────────────────────


def with_retry(
    fn: Callable[[], Any],
    *,
    sleep: Callable[[float], None] = time.sleep,
    retries: int = MAX_RETRIES,
) -> Any:
    """Call ``fn``; on a per-minute rate limit wait 2, 4, 8, ... seconds and try again."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            # ProviderCallError hides the provider's own message, which stays on __cause__.
            seen = " ".join(f"{type(e).__name__} {e}" for e in (exc, exc.__cause__) if e)
            if attempt == retries or not _RATE_LIMITED.search(seen) or _DAILY.search(seen):
                raise
            sleep(BACKOFF_SECONDS * 2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover


# ── targets ──────────────────────────────────────────────────────────────────


def _hits(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"chunk_id": h.chunk_id, **h.metadata} for h in state.get("hits") or []]


def graph_target(item: GoldenItem) -> dict[str, Any]:
    from langchain_core.callbacks import get_usage_metadata_callback

    from taxlens.agent.graph import answer_question

    with get_usage_metadata_callback() as usage:
        result = with_retry(
            lambda: answer_question(item.question, workspace_ids=[PUBLIC_WORKSPACE_ID])
        )
    tokens = sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())
    return {
        "answer": result.get("answer", ""),
        "route": result.get("route"),
        "citations": result.get("citations") or [],
        "calculation": result.get("calculation"),
        "hits": _hits(result),
        "tokens": tokens,
    }


def retrieval_target(item: GoldenItem) -> dict[str, Any]:
    from taxlens.agent.nodes import qa

    result = with_retry(
        lambda: qa.retrieve(
            {"masked_question": item.question, "workspace_ids": [PUBLIC_WORKSPACE_ID]}
        )
    )
    return {"answer": "", "route": "qa", "citations": [], "hits": _hits(result), "tokens": 0}


# ── local dense index ────────────────────────────────────────────────────────


def _corpus_key(raw: Path) -> str:
    """Changes when a PDF, a model or a chunking setting changes (each needs a re-embed)."""
    chunking = (
        f"{settings.embedding_model}|{settings.sparse_model}|{settings.chunk_size}|"
        f"{settings.chunk_overlap}|{settings.contextual_header}"
    )
    h = hashlib.sha256(chunking.encode())
    for pdf in sorted(raw.glob("*.pdf")):
        h.update(pdf.name.encode() + hashlib.sha256(pdf.read_bytes()).digest())
    return h.hexdigest()


def build_local_index(raw: Path, cache: Path = LOCAL_INDEX) -> Any:
    """Every listed PDF in ``raw`` run through the real ingestion pipeline into an InMemoryStore.
    Embedding the corpus takes minutes, so the chunks are cached until a PDF or the model changes.
    """
    from taxlens.retrieval.memory_store import InMemoryStore

    store = InMemoryStore()
    key = _corpus_key(raw)
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            store.upsert([_record(c) for c in saved["chunks"]])
            print(f"local index: {len(saved['chunks'])} chunks from {cache}", file=sys.stderr)
            return store
    cache.parent.mkdir(parents=True, exist_ok=True)
    seed_throwaway(store, raw, cache.with_suffix(".db"))
    chunks = [asdict(c) for ws in store.by_workspace.values() for c in ws.values()]
    cache.write_text(json.dumps({"key": key, "chunks": chunks}, default=str), encoding="utf-8")
    return store


def seed_throwaway(store: Any, raw: Path, db: Path) -> dict[str, int]:
    """Run every listed PDF in ``raw`` through the ingestion pipeline into ``store``, tracking the
    documents in a throwaway SQLite file (so the app's own database is never touched)."""
    from scripts.seed_index import seed
    from taxlens.storage.sqlite_repo import SqliteRepository

    db.unlink(missing_ok=True)
    repo = SqliteRepository(db, migrate=True)
    try:
        return seed(repo, store, raw)
    finally:
        repo.dispose()
        db.unlink(missing_ok=True)


def _record(d: dict[str, Any]) -> Any:
    from taxlens.retrieval.base import ChunkRecord

    if d.get("issued_on"):
        d["issued_on"] = date.fromisoformat(d["issued_on"])
    return ChunkRecord(**d)


# ── running and scoring ──────────────────────────────────────────────────────


def _item_result(
    ref: dict[str, Any],
    outputs: dict[str, Any],
    scores: dict[str, Any],
    comments: dict[str, str],
    latency_ms: int,
    error: str | None,
) -> dict[str, Any]:
    return {
        "id": ref.get("id"),
        "category": ref.get("category"),
        "question": ref.get("question"),
        "answer": outputs.get("answer", ""),
        "route": outputs.get("route"),
        "top_hits": [
            {k: h.get(k) for k in ("act", "section", "circular_no", "notification_no", "page")}
            for h in (outputs.get("hits") or [])[:5]
        ],
        "scores": scores,
        "comments": comments,
        "latency_ms": latency_ms,
        "tokens": outputs.get("tokens", 0),
        "error": error,
    }


def score_item(
    item: GoldenItem, target: Target, evaluators: list[Callable[..., dict[str, Any]]]
) -> dict[str, Any]:
    ref = item.model_dump(mode="json")
    started = time.perf_counter()
    try:
        outputs = target(item)
        error = None
    except Exception as exc:  # one failing question must not sink the run
        outputs, error = {"answer": "", "route": None, "citations": [], "hits": []}, repr(exc)
    latency_ms = round((time.perf_counter() - started) * 1000)
    scores: dict[str, Any] = {}
    comments: dict[str, str] = {}
    failed = error is not None
    for fn in evaluators:
        result: dict[str, Any] = {"key": KEYS.get(fn.__name__, fn.__name__), "score": None}
        if not failed:
            try:
                result = with_retry(partial(fn, outputs, ref))
            except Exception as exc:  # the judge is down: an errored question, not a lost run
                error = f"{result['key']}: {exc!r}"
        scores[result["key"]] = result["score"]
        if result.get("comment"):
            comments[result["key"]] = result["comment"]
    return _item_result(ref, outputs, scores, comments, latency_ms, error)


def _mean(values: list[Any]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1])


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for r in results for k in r["scores"]})
    by_category: dict[str, dict[str, Any]] = defaultdict(dict)
    for cat in sorted({r["category"] for r in results}):
        rows = [r for r in results if r["category"] == cat]
        by_category[cat] = {"n": len(rows)} | {
            k: _mean([r["scores"].get(k) for r in rows]) for k in keys
        }
    latencies = [r["latency_ms"] for r in results]
    return {
        "n": len(results),
        "errors": sum(r["error"] is not None for r in results),
        "metrics": {k: _mean([r["scores"].get(k) for r in results]) for k in keys},
        "by_category": dict(by_category),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "total_tokens": sum(r["tokens"] for r in results),
    }


def markdown(summary: dict[str, Any]) -> str:
    keys = list(summary["metrics"])
    fmt = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    lines = [
        "| metric | all | " + " | ".join(summary["by_category"]) + " |",
        "|---|---:|" + "---:|" * len(summary["by_category"]),
    ]
    for k in keys:
        cats = " | ".join(fmt(c.get(k)) for c in summary["by_category"].values())
        lines.append(f"| {k} | {fmt(summary['metrics'][k])} | {cats} |")
    n_by_cat = " | ".join(str(c["n"]) for c in summary["by_category"].values())
    lines.append(f"| n | {summary['n']} | {n_by_cat} |")
    lines.append("")
    lines.append(
        f"latency p50 {summary['latency_p50_ms']} ms · p95 {summary['latency_p95_ms']} ms · "
        f"tokens {summary['total_tokens']} · errors {summary['errors']}"
    )
    return "\n".join(lines)


def run(
    items: list[GoldenItem],
    target: Target,
    evaluators: list[Callable[..., dict[str, Any]]],
    concurrency: int = CONCURRENCY,
) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(lambda i: score_item(i, target, evaluators), items))


# ── LangSmith experiments ────────────────────────────────────────────────────


def langsmith_client() -> Any:
    """A LangSmith client keyed from settings (values in .env are not exported to os.environ)."""
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    if not key:
        raise SystemExit("LANGSMITH_API_KEY is not set (add it to .env)")
    from langsmith import Client

    return Client(api_key=key)


def from_langsmith_row(row: Any) -> dict[str, Any]:
    """One ExperimentResultRow (run, example, evaluation_results) as a local result item."""
    run, example = row["run"], row["example"]
    scores: dict[str, Any] = {}
    comments: dict[str, str] = {}
    for res in row["evaluation_results"]["results"]:
        scores[res.key] = res.score
        if res.comment:
            comments[res.key] = res.comment
    error = run.error or None
    if error:  # as in score_item: a failed run scores nothing
        scores = dict.fromkeys(scores)
    latency_ms = (
        round((run.end_time - run.start_time).total_seconds() * 1000) if run.end_time else 0
    )
    ref, outputs = example.outputs or {}, run.outputs or {}
    return _item_result(ref, outputs, scores, comments, latency_ms, error)


def run_langsmith(
    subset: str,
    target: Target,
    evaluators: list[Callable[..., dict[str, Any]]],
    *,
    experiment: str,
    metadata: dict[str, Any],
    concurrency: int = CONCURRENCY,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``taxlens-golden-<subset>`` as a LangSmith experiment.

    Returns the local result items and ``{"experiment", "url"}``.
    """
    from langsmith import evaluate

    def ls_target(inputs: dict[str, Any]) -> dict[str, Any]:
        # The targets read only the question; the reference row is the example's outputs.
        return target(GoldenItem.model_construct(question=inputs["question"]))

    results = evaluate(
        ls_target,
        data=f"taxlens-golden-{subset}",
        evaluators=evaluators,
        experiment_prefix=experiment,
        description=f"TaxLens eval: {experiment}",
        metadata=metadata,
        max_concurrency=concurrency,
        client=langsmith_client(),
    )
    rows = [from_langsmith_row(r) for r in results]
    return rows, {"experiment": results.experiment_name, "url": getattr(results, "url", None)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the golden set and score it.")
    p.add_argument("--subset", default="all", help="all, or a subset name in eval/subsets.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "eval" / "results.json")
    p.add_argument("--retrieval-only", action="store_true", help="retrieval metrics, no LLM")
    p.add_argument("--local-index", action="store_true", help="in-memory dense index, no Pinecone")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw", help="PDFs for --local-index")
    judge = p.add_mutually_exclusive_group()
    judge.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    judge.add_argument(
        "--claude-judge",
        nargs="?",
        const=claude_code.DEFAULT_MODEL,
        metavar="MODEL",
        help="judge with Claude Code on your own Claude plan (default %(const)s)",
    )
    p.add_argument("--concurrency", type=int, default=CONCURRENCY)
    p.add_argument("--gemini-rpm", type=int, default=GEMINI_RPM, help="0 = no limit")
    p.add_argument("--groq-rpm", type=int, default=GROQ_RPM, help="0 = no limit")
    p.add_argument("--langsmith", action="store_true", help="run as a LangSmith experiment")
    p.add_argument("--experiment", default="baseline", help="LangSmith experiment name prefix")
    a = p.parse_args(argv)

    judge_model = a.claude_judge or settings.judge_model
    if a.claude_judge:
        claude = claude_code.ClaudeCodeJudge(a.claude_judge)
        evaluator_module.get_judge = lambda: claude

    items = load_subset(a.subset)
    if a.local_index:
        from taxlens.agent.nodes import qa

        store = build_local_index(a.raw)
        qa.get_store = lambda: store  # the graph's retrieval now searches the local index
    if a.retrieval_only:
        target: Target = retrieval_target
        evaluators: list[Callable[..., dict[str, Any]]] = [hit_at_5, retrieval_mrr]
    else:
        from taxlens.llm.providers import limit_rate

        limit_rate({"gemini": a.gemini_rpm, "groq": a.groq_rpm})
        target = graph_target
        evaluators = [*DETERMINISTIC, *([] if a.no_judge else [answer_correctness])]

    meta: dict[str, Any] = {
        "golden_version": GOLDEN_VERSION,
        "subset": a.subset,
        "mode": "retrieval-only" if a.retrieval_only else "full",
        "store": "local dense (BGE only)"
        if a.local_index
        else f"pinecone {settings.pinecone_index}",
        "model": None if a.retrieval_only else settings.llm_model,
        "judge": None if (a.retrieval_only or a.no_judge) else judge_model,
        "embedding": settings.embedding_model,
        "hybrid_alpha": None if a.local_index else settings.hybrid_alpha,
        "k": settings.retrieval_k,
        "prompt_version": PROMPT_VERSION,
    }
    started = time.monotonic()
    if a.langsmith:
        results, experiment = run_langsmith(
            a.subset,
            target,
            evaluators,
            experiment=a.experiment,
            metadata=meta,
            concurrency=a.concurrency,
        )
        meta |= experiment
    else:
        results = run(items, target, evaluators, a.concurrency)
    summary = summarise(results)
    meta |= {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - started, 1),
    }
    report = {"meta": meta, "summary": summary, "items": results}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(markdown(summary))
    print(f"\nwrote {a.out}")
    if meta.get("url"):
        print(f"LangSmith experiment {meta['experiment']}: {meta['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
