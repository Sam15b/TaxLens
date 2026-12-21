"""Vector backend benchmark: the same corpus, questions and timings on Pinecone, Qdrant and Oracle.

    uv run python -m eval.benchmark_backends                                # all three
    uv run python -m eval.benchmark_backends --backends qdrant oracle --strict  # CI's benchmark job
    uv run python -m eval.benchmark_backends --backends qdrant-local        # no server at all
    uv run python -m eval.benchmark_backends --backends pinecone --merge    # add or replace one row
    uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json

Every backend gets throwaway storage (a collection, table or namespace of its own), deleted at the
end whatever happened, and the same three steps:

1. **index**: upsert the CI corpus's chunks, one call per document as scripts/seed_index.py does,
   and wait until every chunk is searchable. The dense BGE vectors are shared by all backends, so
   they are computed once beforehand (and cached in var/local-index.json). The time includes each
   backend's own keyword side: SPLADE (Pinecone) or BM25 (Qdrant) encoding in the app, the Oracle
   Text index syncing on commit.
2. **quality**: the subset's questions through the app's retrieval step (``qa.retrieve``), scored
   by hit@5, MRR and hit@k. ``--full`` runs the whole answer graph instead and adds citation
   precision and the LLM judge (needs the LLM keys).
3. **latency**: ``--warmup`` untimed searches, then ``--queries`` timed ``hybrid_search`` calls,
   one at a time, cycling through the subset's questions. The query vectors are computed
   beforehand, so the time is the store's alone, including its keyword-side query encoding and
   the network.

Backends: ``pinecone`` (PINECONE_API_KEY, the PINECONE_INDEX index), ``qdrant`` (the QDRANT_URL
server), ``oracle`` (ORACLE_DSN), and ``qdrant-local``, Qdrant's in-process mode (a reference
point that needs no server). One that can't be reached is recorded as skipped with the reason;
``--strict`` makes that an error.

Output: ``eval/benchmarks/backends.json`` and a markdown table on stdout. ``--merge`` keeps the
rows of backends not run this time, so a Pinecone row can be added once the key exists. Every row
records the machine it ran on: compare latencies only between rows from the same host.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.evaluators import DETERMINISTIC, answer_correctness, hit_at_5, retrieval_mrr
from eval.experiments import hit_at_k
from eval.run_eval import (
    ROOT,
    Target,
    build_local_index,
    graph_target,
    load_subset,
    retrieval_target,
    run,
    summarise,
)
from eval.schema import GOLDEN_VERSION, GoldenItem
from taxlens.config import settings
from taxlens.retrieval.base import ChunkRecord
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

OUT = ROOT / "eval" / "benchmarks" / "backends.json"
DEFAULT_RAW = ROOT / "data" / "eval_corpus"  # scripts/download_sources.py --subset ci --dest ...
BACKENDS = ("pinecone", "qdrant", "oracle")
CHOICES = (*BACKENDS, "qdrant-local")
WARMUP = 20
QUERIES = 200
VISIBLE_TIMEOUT = 300.0  # seconds Pinecone gets to make every upserted chunk searchable
EXTENSIONS_HINT = "needs the extensions extra: uv sync --extra extensions"


class Skipped(Exception):
    """The backend can't run here (no key, no server, no client library)."""


@dataclass
class Backend:
    name: str
    store: Any
    server: dict[str, Any] = field(default_factory=dict)
    wait_visible: Callable[[int], None] = lambda n: None
    cleanup: Callable[[], None] = lambda: None


# ── backends ─────────────────────────────────────────────────────────────────


def _throwaway(prefix: str, sep: str = "-") -> str:
    return f"{prefix}{sep}{uuid.uuid4().hex[:10]}"


def _qdrant(location: str) -> Backend:
    try:
        from qdrant_client import QdrantClient

        from taxlens.retrieval.qdrant_store import QdrantStore
    except ModuleNotFoundError as exc:
        raise Skipped(EXTENSIONS_HINT) from exc
    key = settings.qdrant_api_key
    client = QdrantClient(location=location, api_key=key.get_secret_value() if key else None)
    collection = _throwaway("taxlens-bench")
    store = QdrantStore(
        client,
        collection=collection,
        dim=settings.embedding_dim,
        section_boost=settings.section_boost,
    )
    try:
        store.ensure_collection()
    except Exception as exc:
        raise Skipped(f"Qdrant at {location} not reachable: {type(exc).__name__}") from exc
    server: dict[str, Any] = {"location": "in-process" if location == ":memory:" else "server"}
    if location != ":memory:":
        try:
            server["version"] = client.info().version
        except Exception:  # an old server without the root endpoint: the version is optional
            server["version"] = None

    def drop() -> None:
        client.delete_collection(collection)

    return Backend("qdrant", store, server, cleanup=drop)


def qdrant_backend() -> Backend:
    return _qdrant(settings.qdrant_url)


def qdrant_local_backend() -> Backend:
    backend = _qdrant(":memory:")
    backend.name = "qdrant-local"
    return backend


def oracle_backend() -> Backend:
    try:
        import oracledb

        from taxlens.retrieval.oracle_store import OracleStore
    except ModuleNotFoundError as exc:
        raise Skipped(EXTENSIONS_HINT) from exc
    try:
        pool = oracledb.create_pool(
            user=settings.oracle_user,
            password=settings.oracle_password.get_secret_value(),
            dsn=settings.oracle_dsn,
            min=1,
            max=2,
        )
        with pool.acquire() as conn:
            version = conn.version
    except oracledb.Error as exc:
        first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise Skipped(f"Oracle at {settings.oracle_dsn} not reachable: {first_line}") from exc
    table = _throwaway("bench", "_")
    store = OracleStore(
        pool, table=table, dim=settings.embedding_dim, section_boost=settings.section_boost
    )
    try:
        store.ensure_schema()
    except Exception:
        pool.close()
        raise

    def drop() -> None:
        with pool.acquire() as conn, conn.cursor() as cur:
            cur.execute(f"DROP TABLE {table} PURGE")
        pool.close()

    return Backend("oracle", store, {"location": "server", "version": version}, cleanup=drop)


def pinecone_backend() -> Backend:
    """The PINECONE_INDEX index, in a namespace of this run only: ``<PINECONE_NAMESPACE_PREFIX>
    bench-<id>-public``, so a CI run's leftovers are found by its own cleanup prefix."""
    if settings.pinecone_api_key is None:
        raise Skipped("PINECONE_API_KEY is not set")
    from taxlens.retrieval.pinecone_store import PineconeStore

    old_prefix = settings.pinecone_namespace_prefix
    store = PineconeStore.from_settings()
    settings.pinecone_namespace_prefix = f"{old_prefix}{_throwaway('bench')}-"

    def wait_visible(n: int) -> None:
        deadline = time.monotonic() + VISIBLE_TIMEOUT
        while store.count(PUBLIC_WORKSPACE_ID) < n:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Pinecone shows fewer than {n} chunks after {VISIBLE_TIMEOUT}s")
            time.sleep(1)

    def cleanup() -> None:
        try:
            store.delete_namespace(PUBLIC_WORKSPACE_ID)
        finally:
            settings.pinecone_namespace_prefix = old_prefix

    server = {
        "location": "managed",
        "index": settings.pinecone_index,
        "region": f"{settings.pinecone_cloud} {settings.pinecone_region}",
    }
    return Backend("pinecone", store, server, wait_visible=wait_visible, cleanup=cleanup)


BUILDERS: dict[str, Callable[[], Backend]] = {
    "pinecone": pinecone_backend,
    "qdrant": qdrant_backend,
    "oracle": oracle_backend,
    "qdrant-local": qdrant_local_backend,
}


# ── the corpus ───────────────────────────────────────────────────────────────


def load_corpus(raw: Path) -> list[ChunkRecord]:
    """The corpus's chunks with their BGE vectors, through the real ingestion pipeline (cached in
    var/local-index.json until a PDF, the model or a chunking setting changes)."""
    if not any(raw.glob("*.pdf")):
        raise SystemExit(
            f"no PDFs in {raw}: uv run python -m scripts.download_sources --subset ci --dest {raw}"
        )
    store = build_local_index(raw)
    return sorted(
        (c for ws in store.by_workspace.values() for c in ws.values()), key=lambda c: c.id
    )


def by_document(chunks: Sequence[ChunkRecord]) -> list[list[ChunkRecord]]:
    docs: dict[str, list[ChunkRecord]] = {}
    for c in chunks:
        docs.setdefault(c.document_id, []).append(c)
    return list(docs.values())


# ── measuring ────────────────────────────────────────────────────────────────


def percentile(values: Sequence[float], q: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 2)
    return round(statistics.quantiles(values, n=100, method="inclusive")[q - 1], 2)


def index_corpus(backend: Backend, chunks: Sequence[ChunkRecord]) -> dict[str, Any]:
    started = time.perf_counter()
    for doc in by_document(chunks):
        backend.store.upsert(doc)
    written = time.perf_counter() - started
    backend.wait_visible(len(chunks))
    seconds = time.perf_counter() - started
    return {
        "chunks": len(chunks),
        "seconds": round(seconds, 2),
        "upsert_seconds": round(written, 2),
        "chunks_per_second": round(len(chunks) / seconds, 1) if seconds else None,
    }


@contextmanager
def searching(store: Any, vectors: dict[str, list[float]]) -> Iterator[None]:
    """The app's retrieval step now searches ``store``, with precomputed query vectors."""
    from taxlens.agent.nodes import qa

    original = qa.get_store, qa.get_query_vector
    qa.get_store = lambda: store
    qa.get_query_vector = lambda text: vectors.get(text) or original[1](text)
    try:
        yield
    finally:
        qa.get_store, qa.get_query_vector = original


def score(
    store: Any, items: list[GoldenItem], vectors: dict[str, list[float]], *, full: bool
) -> dict[str, Any]:
    target: Target = graph_target if full else retrieval_target
    evaluators: list[Callable[..., dict[str, Any]]] = [hit_at_5, retrieval_mrr, hit_at_k]
    if full:
        evaluators += [e for e in DETERMINISTIC if e not in evaluators] + [answer_correctness]
    with searching(store, vectors):
        results = run(items, target, evaluators, concurrency=1)
    s = summarise(results)
    return {
        "errors": s["errors"],
        "metrics": s["metrics"],
        "by_category": s["by_category"],
        "total_tokens": s["total_tokens"],
    }


def time_searches(
    store: Any,
    queries: Sequence[str],
    vectors: dict[str, list[float]],
    *,
    warmup: int = WARMUP,
    n: int = QUERIES,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """``warmup`` untimed then ``n`` timed searches, one at a time, cycling through ``queries``."""

    def search(i: int) -> None:
        q = queries[i % len(queries)]
        store.hybrid_search(
            query_text=q,
            query_vector=vectors[q],
            workspace_ids=[PUBLIC_WORKSPACE_ID],
            k=settings.retrieval_k,
        )

    for i in range(warmup):
        search(i)
    times = []
    for i in range(n):
        started = clock()
        search(warmup + i)
        times.append((clock() - started) * 1000)
    return {
        "warmup": warmup,
        "queries": n,
        "p50_ms": percentile(times, 50),
        "p95_ms": percentile(times, 95),
        "mean_ms": round(statistics.fmean(times), 2) if times else None,
        "max_ms": round(max(times), 2) if times else None,
    }


def host() -> dict[str, Any]:
    return {
        "platform": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
    }


def bench(
    name: str,
    chunks: Sequence[ChunkRecord],
    items: list[GoldenItem],
    vectors: dict[str, list[float]],
    *,
    full: bool = False,
    warmup: int = WARMUP,
    queries: int = QUERIES,
    builders: dict[str, Callable[[], Backend]] = BUILDERS,
) -> dict[str, Any]:
    """One backend's row: indexed, scored and timed, or skipped with the reason."""
    row: dict[str, Any] = {"backend": name, "host": host()}
    try:
        backend = builders[name]()
    except Skipped as exc:
        print(f"{name}: skipped ({exc})", file=sys.stderr)
        return row | {"status": "skipped", "reason": str(exc)}
    try:
        row["server"] = backend.server
        print(f"{name}: indexing {len(chunks)} chunks ...", file=sys.stderr)
        row["index"] = index_corpus(backend, chunks)
        print(f"{name}: scoring {len(items)} questions ...", file=sys.stderr)
        row["quality"] = score(backend.store, items, vectors, full=full)
        print(f"{name}: timing {queries} searches ...", file=sys.stderr)
        row["latency"] = time_searches(
            backend.store, [i.question for i in items], vectors, warmup=warmup, n=queries
        )
    finally:
        backend.cleanup()
    row["mode"] = "full" if full else "retrieval"
    return row | {"status": "ok"}


# ── the report ───────────────────────────────────────────────────────────────


def _fmt(v: Any, digits: int = 3) -> str:
    return "–" if v is None else f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def table(report: dict[str, Any]) -> str:
    """One row per backend, in BACKENDS order then the rest; the numbers exactly as recorded."""
    head = [
        "Backend",
        "hit@5",
        "MRR",
        "citation precision",
        "answer correctness",
        "p50 search ms",
        "p95 search ms",
        f"index time ({report['corpus']['chunks']:,} chunks)",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    order = {name: i for i, name in enumerate(CHOICES)}
    for row in sorted(report["rows"], key=lambda r: order.get(r["backend"], len(order))):
        if row["status"] != "ok":
            lines.append(f"| {row['backend']} | " + " | ".join(["–"] * (len(head) - 1)) + " |")
            continue
        m, lat = row["quality"]["metrics"], row["latency"]
        cells = [
            _fmt(m.get("hit@5")),
            _fmt(m.get("retrieval_mrr")),
            _fmt(m.get("citation_precision")),
            _fmt(m.get("answer_correctness")),
            _fmt(lat["p50_ms"], 1),
            _fmt(lat["p95_ms"], 1),
            f"{row['index']['seconds']:.1f} s",
        ]
        lines.append(f"| {row['backend']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def merge(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """``new`` with the rows of ``old`` that it didn't re-run. Both must be the same corpus,
    subset and settings, or the rows wouldn't be comparable."""
    for key in ("corpus", "subset", "settings", "golden_version"):
        if old.get(key) != new.get(key):
            raise SystemExit(f"can't --merge: {key} differs from the existing report")
    ran = {r["backend"] for r in new["rows"]}
    return new | {"rows": [r for r in old["rows"] if r["backend"] not in ran] + new["rows"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark the vector backends on the same corpus.")
    p.add_argument("--backends", nargs="+", choices=CHOICES, default=list(BACKENDS))
    p.add_argument("--subset", default="ci", help="a subset in eval/subsets.yaml, or all")
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="the corpus PDFs")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--full", action="store_true", help="whole graph + judge (LLM calls)")
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--queries", type=int, default=QUERIES)
    p.add_argument("--merge", action="store_true", help="keep the rows of backends not run")
    p.add_argument("--strict", action="store_true", help="fail when a backend is skipped")
    p.add_argument("--render", type=Path, metavar="JSON", help="print a report's table and exit")
    a = p.parse_args(argv)
    if a.render:
        print(table(json.loads(a.render.read_text(encoding="utf-8"))))
        return 0

    items = load_subset(a.subset)
    chunks = load_corpus(a.raw)
    from taxlens.llm.embeddings import embed_query

    vectors = {i.question: embed_query(i.question) for i in items}
    rows = [
        bench(name, chunks, items, vectors, full=a.full, warmup=a.warmup, queries=a.queries)
        for name in dict.fromkeys(a.backends)
    ]
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "golden_version": GOLDEN_VERSION,
        "subset": a.subset,
        "questions": len(items),
        "corpus": {
            "chunks": len(chunks),
            "documents": len(by_document(chunks)),
            "embedding": settings.embedding_model,
        },
        "settings": {
            "k": settings.retrieval_k,
            "hybrid_alpha": settings.hybrid_alpha,
            "section_boost": settings.section_boost,
        },
        "rows": rows,
    }
    if a.merge and a.out.is_file():
        report = merge(json.loads(a.out.read_text(encoding="utf-8")), report)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(table(report))
    print(f"\nwrote {a.out}")
    skipped = [r["backend"] for r in rows if r["status"] != "ok"]
    if skipped and a.strict:
        print(f"skipped: {', '.join(skipped)} (--strict)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
