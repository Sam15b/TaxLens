"""The eval gate: flag a metric under its floor or regressed against the baseline.

    uv run python -m eval.check_thresholds                      # eval/results.json
    uv run python -m eval.check_thresholds eval/results.json --baseline eval/baseline.json
    uv run python -m eval.check_thresholds r.json --allow-missing   # e.g. a retrieval-only run
    uv run python -m eval.check_thresholds --enforce                # exit 1 on a miss

Report only by default (``[run] enforce = false``): a miss is shown as a warning and the exit code
stays 0, because the free LLM tiers run out of daily requests and that would turn CI red. Set
``enforce = true``, or pass ``--enforce``, to make a miss fail. A run with no results always fails.

Rules (eval/thresholds.toml, docs/06-evaluation.md § 6.5), for every metric in ``[absolute]``:

- the value must be at least the floor;
- it may drop at most ``[regression]`` (per metric, else ``default``) below the baseline;
- a value of ``null`` means no question in the run applies (say, no calc rows): shown as n/a,
  not failed;
- a metric missing from the results (its evaluator never ran) fails, unless ``--allow-missing``.

The run fails as well when more than ``[run] max_error_rate`` of its questions errored, so a run
that broke halfway can't pass on the questions that happened to finish. With no baseline file
only the floors apply. The verdict is written as a markdown table to ``eval/summary.md`` (CI posts
it to the PR) and printed. Exit code 0 = pass or report only, 1 = fail, 2 = no results file.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
EPSILON = 1e-9  # metrics are rounded means; don't fail on float noise


@dataclass
class Row:
    metric: str
    value: float | None
    baseline: float | None
    floor: float
    max_drop: float
    status: str  # pass | fail | n/a | missing
    reason: str = ""


@dataclass
class Verdict:
    rows: list[Row]
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def _metrics(report: dict[str, Any] | None) -> dict[str, Any]:
    return dict(((report or {}).get("summary") or {}).get("metrics") or {})


def check(
    results: dict[str, Any],
    baseline: dict[str, Any] | None,
    cfg: dict[str, Any],
    *,
    allow_missing: bool = False,
) -> Verdict:
    values, base = _metrics(results), _metrics(baseline)
    regression = cfg.get("regression", {})
    default_drop = float(regression.get("default", 0.0))
    verdict = Verdict(rows=[])

    for metric, floor in cfg["absolute"].items():
        max_drop = float(regression.get(metric, default_drop))
        b = base.get(metric)
        if metric not in values:
            status = "n/a" if allow_missing else "missing"
            reason = "" if allow_missing else "not in results (evaluator did not run)"
            verdict.rows.append(Row(metric, None, b, floor, max_drop, status, reason))
            if not allow_missing:
                verdict.failures.append(f"{metric}: {reason}")
            continue
        v = values[metric]
        if v is None:
            verdict.rows.append(Row(metric, None, b, floor, max_drop, "n/a", "no applicable rows"))
            continue
        reasons = []
        if v < floor - EPSILON:
            reasons.append(f"{v:.3f} < floor {floor}")
        if b is not None and b - v > max_drop + EPSILON:
            reasons.append(f"dropped {b - v:.3f} vs baseline {b:.3f} (max {max_drop})")
        status = "fail" if reasons else "pass"
        verdict.rows.append(Row(metric, v, b, floor, max_drop, status, "; ".join(reasons)))
        if reasons:
            verdict.failures.append(f"{metric}: {'; '.join(reasons)}")

    summary = results.get("summary") or {}
    n, errors = int(summary.get("n") or 0), int(summary.get("errors") or 0)
    max_error_rate = float(cfg.get("run", {}).get("max_error_rate", 0.0))
    if n == 0:
        verdict.failures.append("the run has no results")
    elif errors / n > max_error_rate + EPSILON:
        verdict.failures.append(
            f"{errors}/{n} questions errored ({errors / n:.0%} > {max_error_rate:.0%})"
        )

    if baseline is None:
        verdict.notes.append("No baseline yet: only the absolute floors were checked.")
    else:
        for key in ("golden_version", "subset", "mode"):
            r, b = (results.get("meta") or {}).get(key), (baseline.get("meta") or {}).get(key)
            if r != b:
                verdict.notes.append(
                    f"Baseline {key} is {b!r}, this run is {r!r}: not like for like."
                )
    return verdict


def _fmt(v: float | None) -> str:
    return "–" if v is None else f"{v:.3f}"


ICONS = {"pass": "✅", "fail": "❌", "n/a": "➖", "missing": "❌"}


def render(verdict: Verdict, results: dict[str, Any], *, enforce: bool = True) -> str:
    meta, summary = results.get("meta") or {}, results.get("summary") or {}
    miss = "❌" if enforce else "⚠️"
    if verdict.passed:
        head = "✅ passed"
    else:
        head = "❌ failed" if enforce else "⚠️ below target (report only)"
    icons = ICONS | {"fail": miss, "missing": miss}
    lines = [
        f"## Eval gate: {head}",
        "",
        "| metric | value | baseline | Δ | floor | max drop | status |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in verdict.rows:
        delta = "–" if r.value is None or r.baseline is None else f"{r.value - r.baseline:+.3f}"
        lines.append(
            f"| {r.metric} | {_fmt(r.value)} | {_fmt(r.baseline)} | {delta} | {r.floor} | "
            f"{r.max_drop} | {icons[r.status]} |"
        )
    if verdict.failures:
        title = "**Failures**" if enforce else "**Warnings**"
        lines += [
            "",
            title,
            "",
            *[f"- {f}" for f in verdict.failures],
        ]
    if verdict.notes:
        lines += ["", *[f"> {n}" for n in verdict.notes]]
    run = (
        f"golden {meta.get('golden_version')} · subset {meta.get('subset')} · "
        f"model {meta.get('model')} · k {meta.get('k')} · alpha {meta.get('hybrid_alpha')} · "
        f"prompt {meta.get('prompt_version')} · n {summary.get('n')} · "
        f"errors {summary.get('errors')}"
    )
    lines += ["", run]
    if meta.get("url"):
        lines.append(f"LangSmith experiment: [{meta.get('experiment')}]({meta['url']})")
    return "\n".join(lines) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, nargs="?", default=EVAL / "results.json")
    p.add_argument("--baseline", type=Path, default=EVAL / "baseline.json")
    p.add_argument("--thresholds", type=Path, default=EVAL / "thresholds.toml")
    p.add_argument("--summary", type=Path, default=EVAL / "summary.md")
    p.add_argument("--allow-missing", action="store_true", help="don't fail on absent metrics")
    p.add_argument("--enforce", action="store_true", help="exit 1 on a miss, whatever the config")
    a = p.parse_args(argv)

    if not a.results.is_file():
        print(f"no results file {a.results}; run: python -m eval.run_eval", file=sys.stderr)
        return 2
    results = _read_json(a.results)
    baseline = _read_json(a.baseline) if a.baseline.is_file() else None
    cfg = tomllib.loads(a.thresholds.read_text(encoding="utf-8"))

    verdict = check(results, baseline, cfg, allow_missing=a.allow_missing)
    has_results = bool((results.get("summary") or {}).get("n"))
    enforce = a.enforce or bool(cfg.get("run", {}).get("enforce", True)) or not has_results
    text = render(verdict, results, enforce=enforce)
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(text, encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))  # emoji-safe on a cp1252 Windows console
    return 0 if verdict.passed or not enforce else 1


if __name__ == "__main__":
    sys.exit(main())
