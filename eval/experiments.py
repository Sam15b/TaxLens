"""Retrieval experiments E1–E4 and E8: sweep one retrieval setting at a time and score each variant.

    uv run python -m eval.experiments E1 E1b              # offline: local hybrid index, no keys
    uv run python -m eval.experiments E2 E3 E4 --alpha 0.3
    uv run python -m eval.experiments E1 --backend pinecone --full --langsmith --subset ci

| id  | varies                         | values                    | re-index? |
|-----|--------------------------------|---------------------------|-----------|
| E1  | ``HYBRID_ALPHA`` (boost on)    | 1.0 / 0.7 / 0.5 / 0.3 / 0 | no        |
| E1b | ``HYBRID_ALPHA`` (boost off)   | same                      | no        |
| E2  | ``CHUNK_SIZE`` (overlap = 1/8) | 256 / 512 / 1024          | yes       |
| E3  | ``CONTEXTUAL_HEADER``          | on / off                  | yes       |
| E4  | ``RETRIEVAL_K``                | 4 / 8 / 12                | no        |
| E8  | ``RERANK`` (top 20 → top k)    | none / MiniLM / bge-v2-m3 | no        |

E8 runs its cross-encoders on this machine, one question at a time, so its latency column is real
for this CPU. The int8 ``bge-reranker-v2-m3`` stands in for the model Pinecone hosts; with a
``PINECONE_API_KEY`` the hosted one runs too (one request per question of the monthly 500).

Every variant not named keeps the current settings, or ``--alpha`` / ``--k`` when given (run E1
first, then E2–E4 at the winning alpha).

Backends:
- ``local`` (default): a ``HybridMemoryStore`` with the same BGE + SPLADE models and the same
  ``alpha·dense + (1 − alpha)·sparse`` score and RRF section boost as the Pinecone index. Each
  corpus variant (chunk size × header) is embedded once and cached in ``var/experiments/``.
  Retrieval only, so free: no Pinecone writes, no LLM calls.
- ``pinecone``: the live index. Each corpus variant gets its own namespace (``exp-c256-public``,
  ...; the default 512 + header corpus is the app's own ``public``), seeded on first use.
  ``--full`` runs the whole graph and adds citation precision and the LLM judge;
  ``--langsmith`` makes each variant a LangSmith experiment named after it (``E1-a0.7``, ...).
  Free tiers: use ``--subset ci`` and clean up with scripts/cleanup_pinecone.py.

Output: one JSON per experiment in ``var/experiments/`` and a markdown table on stdout, split by
category, ready for docs/experiments/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from eval.evaluators import DETERMINISTIC, answer_correctness, hit_at_5, retrieval_mrr
from eval.run_eval import (
    CONCURRENCY,
    ROOT,
    Target,
    _corpus_key,
    graph_target,
    load_subset,
    retrieval_target,
    run,
    run_langsmith,
    seed_throwaway,
    summarise,
)
from eval.schema import GOLDEN_VERSION
from taxlens.config import settings

OUT = ROOT / "var" / "experiments"
ALPHAS = (1.0, 0.7, 0.5, 0.3, 0.0)
MINILM = "Xenova/ms-marco-MiniLM-L-6-v2"  # 80 MB, English
BGE_V2_M3 = "BAAI/bge-reranker-v2-m3-int8"  # 570 MB
RETRIEVAL_CATEGORIES = ("act_section", "act_mapping", "circular", "gst_notification", "multi_hop")


@dataclass(frozen=True)
class Variant:
    name: str
    alpha: float
    section_boost: bool = True
    chunk_size: int = 512
    contextual_header: bool = True
    k: int = 8
    rerank: str = "none"
    rerank_model: str | None = None  # None: the configured model

    @property
    def chunk_overlap(self) -> int:
        return self.chunk_size // 8

    @property
    def corpus(self) -> str:
        """The index this variant needs: one per chunk size × header setting."""
        return f"c{self.chunk_size}" + ("" if self.contextual_header else "-nohdr")

    def settings(self) -> dict[str, Any]:
        return {
            "hybrid_alpha": self.alpha,
            "section_boost": self.section_boost,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "contextual_header": self.contextual_header,
            "retrieval_k": self.k,
            "rerank": self.rerank,
            **({"rerank_local_model": self.rerank_model} if self.rerank_model else {}),
        }


def variants(experiment: str, base: Variant) -> list[Variant]:
    if experiment == "E1":
        return [replace(base, name=f"E1-a{a}", alpha=a) for a in ALPHAS]
    if experiment == "E1b":
        return [replace(base, name=f"E1b-a{a}", alpha=a, section_boost=False) for a in ALPHAS]
    if experiment == "E2":
        return [replace(base, name=f"E2-c{c}", chunk_size=c) for c in (256, 512, 1024)]
    if experiment == "E3":
        return [
            replace(base, name="E3-header", contextual_header=True),
            replace(base, name="E3-no-header", contextual_header=False),
        ]
    if experiment == "E4":
        return [replace(base, name=f"E4-k{k}", k=k) for k in (4, 8, 12)]
    if experiment == "E8":
        rows = [
            replace(base, name="E8-none", rerank="none"),
            replace(base, name="E8-minilm", rerank="local", rerank_model=MINILM),
            replace(base, name="E8-bge-v2-m3", rerank="local", rerank_model=BGE_V2_M3),
        ]
        if settings.pinecone_api_key:
            rows.append(replace(base, name="E8-pinecone", rerank="pinecone"))
        return rows
    raise SystemExit(f"unknown experiment {experiment!r} (E1, E1b, E2, E3, E4, E8)")


@contextmanager
def overrides(**values: Any) -> Iterator[None]:
    """Set settings fields for the duration of a block (the app reads them at call time)."""
    old = {k: getattr(settings, k) for k in values}
    for k, v in values.items():
        setattr(settings, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(settings, k, v)


@contextmanager
def failures_are_fatal() -> Iterator[None]:
    """The app answers with the search order when its reranker fails. In an experiment that would
    score the search order under the reranker's name, so any failure stops the run."""
    from taxlens.agent.nodes import qa

    original, errors = qa.get_reranker, []

    def get_reranker() -> Any:
        reranker = original()
        if reranker is None:
            return None

        def recording(question: str, texts: Any) -> list[float]:
            try:
                return reranker(question, texts)
            except Exception as exc:
                errors.append(exc)
                raise

        return recording

    qa.get_reranker = get_reranker
    try:
        yield
    finally:
        qa.get_reranker = original
    if errors:
        raise SystemExit(f"the reranker failed on {len(errors)} questions: {errors[0]!r}")


def hit_at_k(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """1 if any expected source is anywhere in the k retrieved chunks: what the LLM gets to see."""
    mrr = retrieval_mrr(outputs, reference_outputs)["score"]
    return {"key": "hit@k", "score": None if mrr is None else int(mrr > 0)}


# ── stores ───────────────────────────────────────────────────────────────────


def local_store(variant: Variant, raw: Path, cache_dir: Path = OUT) -> Any:
    """The variant's corpus in a HybridMemoryStore, embedded once and cached as JSON."""
    from taxlens.retrieval.hybrid_memory_store import HybridMemoryStore

    store = HybridMemoryStore()
    cache_file = cache_dir / f"index-{variant.corpus}.json"
    with overrides(**variant.settings()):
        key = _corpus_key(raw)
        if cache_file.is_file():
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            if saved.get("key") == key:
                store.load(saved["rows"])
                print(f"{variant.corpus}: {len(store.records)} chunks (cached)", file=sys.stderr)
                return store
        cache_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        seed_throwaway(store, raw, cache_dir / f"index-{variant.corpus}.db")
        print(
            f"{variant.corpus}: embedded {len(store.records)} chunks "
            f"in {time.monotonic() - started:.0f}s",
            file=sys.stderr,
        )
        payload = {"key": key, "rows": store.dump()}
        cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
    return store


def pinecone_store(variant: Variant, raw: Path) -> Any:
    """The live index, in the variant's own namespace (seeded on first use)."""
    from taxlens.retrieval.pinecone_store import PineconeStore
    from taxlens.storage.models import PUBLIC_WORKSPACE_ID

    store = PineconeStore.from_settings()
    if store.count(PUBLIC_WORKSPACE_ID) == 0:
        with overrides(**variant.settings()):
            print(f"seeding namespace {pinecone_prefix(variant)}public ...", file=sys.stderr)
            seed_throwaway(store, raw, OUT / f"seed-{variant.corpus}.db")
    return store


def pinecone_prefix(variant: Variant) -> str:
    """``""`` for the app's default corpus (c512 with headers), ``exp-<corpus>-`` otherwise."""
    return "" if variant.corpus == "c512" else f"exp-{variant.corpus}-"


# ── running ──────────────────────────────────────────────────────────────────


def run_variant(
    variant: Variant,
    store: Any,
    items: list[Any],
    *,
    full: bool = False,
    langsmith: bool = False,
    subset: str = "all",
) -> dict[str, Any]:
    from taxlens.agent.nodes import qa

    store.alpha, store.section_boost = variant.alpha, variant.section_boost
    target: Target = graph_target if full else retrieval_target
    evaluators: list[Callable[..., dict[str, Any]]] = [hit_at_5, retrieval_mrr, hit_at_k]
    if full:
        evaluators += [e for e in DETERMINISTIC if e not in evaluators] + [answer_correctness]
    started = time.monotonic()
    original_store = qa.get_store
    qa.get_store = lambda: store
    try:
        with overrides(**variant.settings()), failures_are_fatal():
            if langsmith:
                meta = {"golden_version": GOLDEN_VERSION, **asdict(variant)}
                results, info = run_langsmith(
                    subset, target, evaluators, experiment=variant.name, metadata=meta
                )
            else:
                # one at a time without LLM calls, so the latencies don't include each other
                results, info = run(items, target, evaluators, CONCURRENCY if full else 1), {}
    finally:
        qa.get_store = original_store
    return {
        "variant": asdict(variant),
        "summary": summarise(results),
        "seconds": round(time.monotonic() - started, 1),
        **info,
    }


def table(rows: list[dict[str, Any]]) -> str:
    """Variant × metric, plus hit@5 per retrieval category."""
    fmt = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    metrics = ["hit@5", "retrieval_mrr", "hit@k"]
    if any("citation_precision" in r["summary"]["metrics"] for r in rows):
        metrics.append("citation_precision")
    cats = [c for c in RETRIEVAL_CATEGORIES if any(c in r["summary"]["by_category"] for r in rows)]
    timed = any(r["variant"]["rerank"] != "none" for r in rows)
    head = ["variant", *metrics, *(f"hit@5 {c}" for c in cats)]
    if timed:
        head += ["p50 ms", "p95 ms"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for r in rows:
        s = r["summary"]
        cells = [fmt(s["metrics"].get(m)) for m in metrics]
        cells += [fmt(s["by_category"].get(c, {}).get("hit@5")) for c in cats]
        if timed:
            cells += [str(s["latency_p50_ms"]), str(s["latency_p95_ms"])]
        name = r["variant"]["name"]
        if r.get("url"):
            name = f"[{name}]({r['url']})"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run retrieval experiments E1–E4 and E8.")
    p.add_argument("experiments", nargs="+", help="E1, E1b, E2, E3, E4, E8")
    p.add_argument("--subset", default="all", help="all, or a subset in eval/subsets.yaml")
    p.add_argument("--backend", choices=["local", "pinecone"], default="local")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--alpha", type=float, default=None, help="alpha for E2–E4 (default: settings)")
    p.add_argument("--k", type=int, default=None, help="k for E1–E3 (default: settings)")
    p.add_argument("--full", action="store_true", help="whole graph + judge (LLM calls)")
    p.add_argument("--langsmith", action="store_true", help="one LangSmith experiment per variant")
    a = p.parse_args(argv)
    if a.backend == "local" and (a.full or a.langsmith):
        p.error("--full and --langsmith need --backend pinecone")

    base = Variant(
        name="base",
        alpha=settings.hybrid_alpha if a.alpha is None else a.alpha,
        section_boost=settings.section_boost,
        chunk_size=settings.chunk_size,
        contextual_header=settings.contextual_header,
        k=settings.retrieval_k if a.k is None else a.k,
    )
    items = load_subset(a.subset)
    _cache_query_vectors()
    OUT.mkdir(parents=True, exist_ok=True)
    for experiment in a.experiments:
        rows = []
        stores: dict[str, Any] = {}
        planned = variants(experiment, base)
        if experiment == "E8":  # untimed: encodes each question once, which every variant reuses
            planned.insert(0, replace(planned[0], name="warm-up"))
        for v in planned:
            if v.corpus not in stores:
                stores.clear()  # one corpus in memory at a time
                if a.backend == "local":
                    stores[v.corpus] = local_store(v, a.raw)
                else:
                    settings.pinecone_namespace_prefix = pinecone_prefix(v)
                    stores[v.corpus] = pinecone_store(v, a.raw)
            if a.backend == "pinecone":
                settings.pinecone_namespace_prefix = pinecone_prefix(v)
            rows.append(
                run_variant(
                    v,
                    stores[v.corpus],
                    items,
                    full=a.full,
                    langsmith=a.langsmith,
                    subset=a.subset,
                )
            )
            print(f"  {v.name}: {rows[-1]['summary']['metrics']}", file=sys.stderr)
        rows = [r for r in rows if r["variant"]["name"] != "warm-up"]
        report = {
            "experiment": experiment,
            "backend": a.backend,
            "subset": a.subset,
            "golden_version": GOLDEN_VERSION,
            "embedding": settings.embedding_model,
            "sparse": settings.sparse_model,
            "rows": rows,
        }
        out = OUT / f"{experiment}-{a.backend}-{a.subset}.json"
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\n### {experiment} ({a.backend}, subset {a.subset}, n={len(items)})\n")
        print(table(rows))
        print(f"\nwrote {out}")
    return 0


def _cache_query_vectors() -> None:
    """Every variant asks the same questions: embed each query once per process."""
    from taxlens.agent.nodes import qa

    qa.get_query_vector = cache(qa.get_query_vector)


if __name__ == "__main__":
    sys.exit(main())
