"""Invariants of the GitHub Actions workflows that a careless edit would break silently.

Nothing here runs a workflow: CI itself shows whether they work. These pin what costs free-tier
quota or production data when it goes wrong (docs/08-deployment-cicd.md § 8.4-8.6).
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def workflow(name: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return list(job["steps"])


def step_running(job: dict[str, Any], command: str) -> dict[str, Any]:
    matches = [s for s in steps(job) if command in s.get("run", "")]
    assert len(matches) == 1, f"want one step running {command!r}, found {len(matches)}"
    return matches[0]


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    return workflow("ci.yml")


def test_eval_uses_the_ci_index_and_a_per_run_namespace(ci: dict[str, Any]) -> None:
    env = ci["jobs"]["eval"]["env"]
    assert env["PINECONE_INDEX"] == "taxlens-ci"
    assert "${{ github.run_id }}" in env["PINECONE_NAMESPACE_PREFIX"]
    assert env["PINECONE_NAMESPACE_PREFIX"].startswith("ci-")


def test_eval_skips_fork_prs(ci: dict[str, Any]) -> None:
    assert "head.repo.full_name == github.repository" in ci["jobs"]["eval"]["if"]


def test_eval_cleans_up_its_namespaces_whatever_happened(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["eval"]
    cleanup = step_running(job, "scripts.cleanup_pinecone")
    assert cleanup["if"].startswith("always()")
    assert '--prefix "$PINECONE_NAMESPACE_PREFIX"' in cleanup["run"]
    gate = step_running(job, "eval.check_thresholds")
    assert steps(job).index(cleanup) > steps(job).index(gate)


def test_eval_runs_the_ci_subset_and_the_gate(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["eval"]
    assert "--subset ci" in step_running(job, "eval.run_eval")["run"]
    assert "--subset ci" in step_running(job, "scripts.download_sources")["run"]
    assert "--wait" in step_running(job, "scripts.seed_index")["run"]
    step_running(job, "eval.check_thresholds")


def test_the_image_is_only_built_after_the_eval_gate(ci: dict[str, Any]) -> None:
    build = ci["jobs"]["build"]
    assert "eval" in build["needs"]
    assert "!failure()" in build["if"]  # a failed gate skips build, so deploy never runs


def test_eval_publishes_its_summary_even_when_the_gate_fails(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["eval"]
    summary = step_running(job, "GITHUB_STEP_SUMMARY")
    comment = step_running(job, "issues/comments/")
    upload = next(s for s in steps(job) if s.get("uses", "").startswith("actions/upload-artifact"))
    for step in (summary, comment, upload):
        assert step["if"].startswith("always()")
    assert "eval/results.json" in upload["with"]["path"]
    assert job["permissions"]["pull-requests"] == "write"


def test_the_pr_comment_is_edited_not_repeated(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["eval"]
    marker = "<!-- taxlens-eval -->"
    assert marker in step_running(job, "GITHUB_STEP_SUMMARY")["run"]
    comment = step_running(job, "issues/comments/")["run"]
    assert marker in comment and "github-actions[bot]" in comment and "PATCH" in comment
