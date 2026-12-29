"""Invariants of the GitHub Actions workflows that a careless edit would break silently.

Nothing here runs a workflow: CI itself shows whether they work. These pin what costs free-tier
quota or production data when it goes wrong (docs/08-deployment-cicd.md § 8.4-8.6).
"""

import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def workflow(name: str) -> dict[Any, Any]:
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
    assert "head.repo.full_name == github.repository" in ci["jobs"]["eval-keys"]["if"]
    assert "eval-keys" in ci["jobs"]["eval"]["needs"]  # a skipped eval-keys skips eval too


@pytest.mark.parametrize("name", ["ci.yml", "nightly-eval.yml"])
def test_eval_runs_only_when_eval_keys_found_the_secrets(name: str) -> None:
    jobs = workflow(name)["jobs"]
    assert jobs["eval"]["if"] == "needs.eval-keys.outputs.ready == 'true'"
    assert jobs["eval-keys"]["outputs"]["ready"] == "${{ steps.check.outputs.ready }}"
    assert jobs["eval-keys"]["env"]["EVAL_REQUIRED"] == "${{ vars.EVAL_REQUIRED }}"


def run_key_check(name: str, tmp_path: Path, **env: str) -> tuple[int, str]:
    """The eval-keys step of a workflow, run by bash: (exit code, what it wrote to the outputs)."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    script = workflow(name)["jobs"]["eval-keys"]["steps"][0]["run"]
    outputs, summary = tmp_path / "outputs", tmp_path / "summary"
    full_env = {
        "PATH": os.environ.get("PATH", ""),
        "GITHUB_OUTPUT": str(outputs),
        "GITHUB_STEP_SUMMARY": str(summary),
        **env,
    }
    done = subprocess.run(  # noqa: S603 - our own workflow step, fixed arguments
        [bash, "-e"], input=script.encode(), env=full_env, capture_output=True, check=False
    )
    return done.returncode, outputs.read_text(encoding="utf-8").strip()


KEYS = {
    "PINECONE_API_KEY": "p",
    "GOOGLE_API_KEY": "g",
    "GROQ_API_KEY": "q",
    "LANGSMITH_API_KEY": "l",
}


@pytest.mark.parametrize("name", ["ci.yml", "nightly-eval.yml"])
def test_no_keys_yet_skips_the_eval_without_failing(name: str, tmp_path: Path) -> None:
    assert run_key_check(name, tmp_path) == (0, "ready=false")


@pytest.mark.parametrize("name", ["ci.yml", "nightly-eval.yml"])
def test_with_eval_required_a_missing_key_fails(name: str, tmp_path: Path) -> None:
    env = {k: v for k, v in KEYS.items() if k != "GROQ_API_KEY"}
    assert run_key_check(name, tmp_path, EVAL_REQUIRED="true", **env) == (1, "ready=false")


@pytest.mark.parametrize("name", ["ci.yml", "nightly-eval.yml"])
def test_all_keys_set_runs_the_eval(name: str, tmp_path: Path) -> None:
    assert run_key_check(name, tmp_path, EVAL_REQUIRED="true", **KEYS) == (0, "ready=true")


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


def test_deploy_is_opt_in(ci: dict[str, Any]) -> None:
    jobs = ci["jobs"]  # no Azure account needed: smoke is skipped with deploy
    assert "vars.DEPLOY_ENABLED == 'true'" in jobs["deploy"]["if"]
    assert jobs["smoke"]["needs"] == "deploy" and "if" not in jobs["smoke"]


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


def test_the_dependency_audit_warns_but_never_blocks(ci: dict[str, Any]) -> None:
    step = step_running(ci["jobs"]["dependency-audit"], "pip-audit")
    assert "::warning::" in step["run"] and "exit 1" not in step["run"]
    assert "dependency-audit" not in ci["jobs"]["build"]["needs"]


def test_dependabot_covers_python_and_actions_weekly() -> None:
    config = yaml.safe_load((WORKFLOWS.parent / "dependabot.yml").read_text(encoding="utf-8"))
    updates = {u["package-ecosystem"]: u for u in config["updates"]}
    assert set(updates) == {"uv", "github-actions"}
    for update in updates.values():
        assert update["schedule"]["interval"] == "weekly"
        assert update["groups"]  # one PR, not one per package: each costs an eval run


def test_lint_test_installs_the_extensions_extra(ci: dict[str, Any]) -> None:
    """Otherwise the Qdrant unit and contract tests skip there without anyone noticing."""
    step_running(ci["jobs"]["lint-test"], "uv sync --frozen --extra extensions")


def test_the_qdrant_job_runs_a_server_of_the_clients_version(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["qdrant"]
    step_running(job, "pytest -m qdrant")
    image = job["services"]["qdrant"]["image"]
    lock = tomllib.loads((WORKFLOWS.parents[1] / "uv.lock").read_text(encoding="utf-8"))
    (client,) = [p["version"] for p in lock["package"] if p["name"] == "qdrant-client"]
    assert image.startswith("qdrant/qdrant:v")
    server = image.split(":v")[1]
    # qdrant-client warns when the server's minor version is more than one away from its own.
    assert server.split(".")[:2] == client.split(".")[:2], (image, client)
    compose = (WORKFLOWS.parents[1] / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"image: {image}" in compose


def test_the_oracle_job_runs_the_compose_image_with_oracle_text(ci: dict[str, Any]) -> None:
    job = ci["jobs"]["oracle"]
    step_running(job, "pytest -m oracle")
    step_running(job, "uv sync --frozen --extra extensions")
    step_running(job, "scripts.init_oracle")
    image = job["services"]["oracle"]["image"]
    assert image.startswith("gvenzl/oracle-free:23.")
    assert "slim" not in image  # the -slim images have Oracle Text uninstalled
    compose = (WORKFLOWS.parents[1] / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"image: {image}" in compose


def test_requirements_txt_lists_what_pyproject_does() -> None:
    """Dependabot edits pyproject.toml and uv.lock only, so requirements.txt would drift."""
    root = WORKFLOWS.parents[1]

    def listed(name: str) -> set[str]:
        lines = (root / name).read_text(encoding="utf-8").splitlines()
        wanted = (line.split(" #")[0].strip() for line in lines)
        return {line for line in wanted if line and not line.startswith(("#", "-r"))}

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert listed("requirements.txt") == set(pyproject["project"]["dependencies"])
    assert listed("requirements-dev.txt") == set(pyproject["dependency-groups"]["dev"])


@pytest.fixture(scope="module")
def nightly() -> dict[Any, Any]:
    return workflow("nightly-eval.yml")


def test_nightly_runs_at_two_am_ist_and_by_hand(nightly: dict[Any, Any]) -> None:
    triggers = nightly[True]  # YAML 1.1 reads the key `on` as true
    assert triggers["schedule"] == [{"cron": "30 20 * * *"}]
    assert triggers["workflow_dispatch"]["inputs"]["subset"]["default"] == "all"


def test_nightly_is_a_langsmith_experiment_in_its_own_namespace(nightly: dict[str, Any]) -> None:
    job = nightly["jobs"]["eval"]
    assert job["env"]["PINECONE_NAMESPACE_PREFIX"].startswith("nightly-")
    assert job["env"]["EXPERIMENT"] == "nightly-${{ github.run_number }}"
    run = step_running(job, "eval.run_eval")["run"]
    assert "--langsmith" in run and '--experiment "$EXPERIMENT"' in run
    assert step_running(job, "scripts.cleanup_pinecone")["if"].startswith("always()")
    assert step_running(job, "eval.check_thresholds")["continue-on-error"] is True


def test_nightly_runs_the_cosmos_contract_tests(nightly: dict[str, Any]) -> None:
    job = nightly["jobs"]["cosmos"]
    assert "azure-cosmos-emulator" in job["services"]["cosmos"]["image"]
    step_running(job, "pytest -m cosmos")


def test_baseline_updates_only_by_hand_on_main_through_a_pr() -> None:
    wf = workflow("update-baseline.yml")
    assert set(wf[True]) == {"workflow_dispatch"}
    job = wf["jobs"]["baseline"]
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert "--subset ci" in step_running(job, "eval.run_eval")["run"]
    assert "eval/baseline.json" in step_running(job, "jq '{meta, summary}'")["run"]
    pr = step_running(job, "gh pr create")["run"]
    assert '--title "chore(eval): update baseline"' in pr and "--base main" in pr
    assert step_running(job, "scripts.cleanup_pinecone")["if"].startswith("always()")
    assert job["env"]["PINECONE_NAMESPACE_PREFIX"].startswith("baseline-")


def test_the_benchmark_runs_the_ci_jobs_servers_and_fails_on_a_skip(ci: dict[str, Any]) -> None:
    """The benchmark measures the same Qdrant and Oracle the contract tests pass on, and a backend
    that didn't come up fails the run instead of leaving its row out."""
    wf = workflow("benchmark.yml")
    assert set(wf[True]) == {"workflow_dispatch", "pull_request"}
    assert "taxlens/retrieval/**" in wf[True]["pull_request"]["paths"]
    job = wf["jobs"]["backends"]
    for name in ("qdrant", "oracle"):
        assert job["services"][name]["image"] == ci["jobs"][name]["services"][name]["image"]
    run = step_running(job, "eval.benchmark_backends --backends")["run"]
    assert "--strict" in run and "backends=(qdrant oracle)" in run
    step_running(job, "uv sync --frozen --extra extensions")
    assert step_running(job, "scripts.cleanup_pinecone")["if"].startswith("always()")
    assert job["env"]["PINECONE_INDEX"] == "taxlens-ci"


@pytest.mark.parametrize(
    "name", ["ci.yml", "nightly-eval.yml", "update-baseline.yml", "benchmark.yml"]
)
def test_every_namespace_prefix_is_one_cleanup_accepts(name: str) -> None:
    from scripts.cleanup_pinecone import check_prefix

    for job in workflow(name)["jobs"].values():
        prefix = job.get("env", {}).get("PINECONE_NAMESPACE_PREFIX")
        if prefix:  # as rendered at run time, e.g. ci-123-1-
            rendered = prefix.replace("${{ github.run_id }}", "123").replace(
                "${{ github.run_attempt }}", "1"
            )
            assert "${{" not in rendered
            assert check_prefix(rendered) == rendered


def test_the_spacy_model_metadata_matches_its_wheel() -> None:
    """Without it (or with another version) uv downloads the wheel to lock anything, which is a 401
    inside Dependabot: every Python update failed until day 24."""
    pyproject = tomllib.loads((WORKFLOWS.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    [url] = [d for d in pyproject["project"]["dependencies"] if d.startswith("en_core_web_sm")]
    [meta] = pyproject["tool"]["uv"]["dependency-metadata"]
    assert meta["name"] == "en-core-web-sm" and f"en_core_web_sm-{meta['version']}-" in url
