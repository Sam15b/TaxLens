"""The eval gate on hand-made results.json files: pass, floor breach, regression and edge cases."""

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from eval import check_thresholds as gate

CFG = tomllib.loads((gate.EVAL / "thresholds.toml").read_text(encoding="utf-8"))

GOOD = {
    "hit@5": 0.92,
    "retrieval_mrr": 0.80,  # not gated: no floor in thresholds.toml
    "citation_precision": 0.90,
    "citation_validity": 1.0,
    "must_include_rate": 0.80,
    "answer_correctness": 0.78,
    "refusal_accuracy": 0.95,
    "calc_exact": 1.0,
}


def report(n: int = 41, errors: int = 0, **metrics: float | None) -> dict[str, Any]:
    return {
        "meta": {"golden_version": "v1", "subset": "ci", "mode": "full", "model": "m", "k": 8},
        "summary": {"n": n, "errors": errors, "metrics": GOOD | metrics},
    }


def failed(verdict: gate.Verdict) -> list[str]:
    return [r.metric for r in verdict.rows if r.status in ("fail", "missing")]


def test_a_good_run_passes() -> None:
    verdict = gate.check(report(), report(), CFG)
    assert verdict.passed and not failed(verdict)
    assert {r.metric for r in verdict.rows} == set(CFG["absolute"])


def test_a_regression_fails_even_above_the_floor() -> None:
    # hit@5 0.92 -> 0.87: still over the 0.85 floor, but a 0.05 drop > 0.03 allowed
    verdict = gate.check(report(**{"hit@5": 0.87}), report(), CFG)
    assert not verdict.passed and failed(verdict) == ["hit@5"]
    assert "dropped 0.050" in verdict.failures[0]


def test_below_the_floor_fails_without_a_baseline() -> None:
    verdict = gate.check(report(citation_validity=0.95), None, CFG)
    assert failed(verdict) == ["citation_validity"]
    assert any("No baseline" in n for n in verdict.notes)


def test_the_judge_gets_a_wider_tolerance() -> None:
    assert gate.check(report(answer_correctness=0.74), report(), CFG).passed  # -0.04 <= 0.05
    assert not gate.check(report(answer_correctness=0.72), report(), CFG).passed  # -0.06


def test_a_drop_of_exactly_the_tolerance_passes() -> None:
    assert gate.check(report(must_include_rate=0.77), report(), CFG).passed  # 0.80 - 0.03


def test_improvement_and_null_metrics_pass() -> None:
    verdict = gate.check(report(calc_exact=None, refusal_accuracy=1.0), report(), CFG)
    assert verdict.passed
    calc = next(r for r in verdict.rows if r.metric == "calc_exact")
    assert calc.status == "n/a"


def test_a_missing_metric_fails_unless_allowed() -> None:
    results = report()
    del results["summary"]["metrics"]["answer_correctness"]  # e.g. run with --no-judge
    assert failed(gate.check(results, None, CFG)) == ["answer_correctness"]
    assert gate.check(results, None, CFG, allow_missing=True).passed


def test_too_many_errors_fail_the_run() -> None:
    assert gate.check(report(n=40, errors=2), None, CFG).passed  # 5% is allowed
    verdict = gate.check(report(n=40, errors=3), None, CFG)
    assert not verdict.passed and "3/40 questions errored" in verdict.failures[0]
    assert not gate.check(report(n=0), None, CFG).passed


def test_a_baseline_from_another_golden_version_is_flagged() -> None:
    base = report()
    base["meta"]["golden_version"] = "v0"
    verdict = gate.check(report(), base, CFG)
    assert verdict.passed and any("golden_version" in n for n in verdict.notes)


def write(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_main_writes_the_summary_and_exits_by_verdict(tmp_path: Path) -> None:
    base = write(tmp_path / "baseline.json", report())
    summary = tmp_path / "summary.md"
    args = ["--baseline", str(base), "--summary", str(summary)]

    good = write(tmp_path / "good.json", report())
    assert gate.main([str(good), *args]) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("## Eval gate: ✅ passed")
    assert "| hit@5 | 0.920 | 0.920 | +0.000 | 0.85 | 0.03 | ✅ |" in text

    bad = write(tmp_path / "bad.json", report(**{"hit@5": 0.80}))
    assert gate.main([str(bad), *args, "--enforce"]) == 1
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("## Eval gate: ❌ failed")
    assert "| hit@5 | 0.800 | 0.920 | -0.120 | 0.85 | 0.03 | ❌ |" in text
    assert "- hit@5: 0.800 < floor 0.85; dropped 0.120" in text


def test_by_default_a_miss_is_reported_but_does_not_fail(tmp_path: Path) -> None:
    assert CFG["run"]["enforce"] is False
    summary = tmp_path / "s.md"
    args = ["--baseline", str(tmp_path / "nope.json"), "--summary", str(summary)]
    # the judge's daily quota ran out mid-run
    bad = write(tmp_path / "bad.json", report(errors=23, answer_correctness=0.643))
    assert gate.main([str(bad), *args]) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("## Eval gate: ⚠️ below target (report only)")
    assert "- answer_correctness: 0.643 < floor 0.7" in text
    assert "23/41 questions errored" in text and "❌" not in text


def test_a_run_with_no_results_fails_even_when_report_only(tmp_path: Path) -> None:
    empty = write(tmp_path / "empty.json", report(n=0))
    assert gate.main([str(empty), "--summary", str(tmp_path / "s.md")]) == 1


def test_enforcing_is_the_default_when_the_config_does_not_say(tmp_path: Path) -> None:
    cfg = tmp_path / "t.toml"
    cfg.write_text('[absolute]\n"hit@5" = 0.85\n', encoding="utf-8")
    bad = write(tmp_path / "bad.json", report(**{"hit@5": 0.80}))
    args = [str(bad), "--thresholds", str(cfg), "--summary", str(tmp_path / "s.md")]
    assert gate.main(args) == 1


def test_main_without_a_baseline_file(tmp_path: Path) -> None:
    good = write(tmp_path / "r.json", report())
    summary = tmp_path / "s.md"
    missing = tmp_path / "nope.json"
    assert gate.main([str(good), "--baseline", str(missing), "--summary", str(summary)]) == 0
    assert "No baseline yet" in summary.read_text(encoding="utf-8")


def test_main_without_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert gate.main([str(tmp_path / "none.json")]) == 2
    assert "run: python -m eval.run_eval" in capsys.readouterr().err
