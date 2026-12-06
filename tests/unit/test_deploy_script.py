"""infra/deploy.sh against a fake `az` (tests/fixtures/fake_az.py): what it creates, and that a
second run creates nothing. The real Azure run is manual (it needs `az login` and a subscription).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from taxlens.storage.cosmos_repo import CONTAINERS

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "infra" / "deploy.sh"
FAKE_AZ = ROOT / "tests" / "fixtures" / "fake_az.py"
MUTATING = {"create", "set", "register", "recover", "update", "delete", "upload"}


def find_bash() -> str | None:
    """Git Bash on Windows (System32 bash.exe is WSL and can't run this Python); else bash."""
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            for parent in Path(git).resolve().parents:
                candidate = parent / "bin" / "bash.exe"
                if candidate.exists():
                    return str(candidate)
        return None
    return shutil.which("bash")


def command(call: list[str]) -> list[str]:
    """The command words of an az call: `storage account create -n x` -> the first three."""
    words = []
    for word in call:
        if word.startswith("-"):
            break
        words.append(word)
    return words


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


@dataclass
class Run:
    code: int
    output: str
    calls: list[list[str]]

    def mutations(self) -> list[list[str]]:
        return [c for c in self.calls if command(c)[-1] in MUTATING]

    def created(self, *path: str) -> list[list[str]]:
        n = len(path)
        return [c for c in self.calls if c[:n] == list(path) and c[n] == "create"]


class Deploy:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        python = Path(sys.executable).as_posix()
        fake = bin_dir / "az"
        fake.write_text(
            f'#!/usr/bin/env bash\nexec "{python}" "{FAKE_AZ.as_posix()}" "$@"\n', newline="\n"
        )
        fake.chmod(0o755)
        self.config = tmp / "config.env"
        self.config.write_text("SUFFIX=abc123\n", encoding="utf-8")
        self.state = tmp / "state.json"
        self.env = {
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "CONFIG": self.config.as_posix(),
            "RETRY_WAIT": "0",
            "FAKE_AZ_STATE": self.state.as_posix(),
            "FAKE_AZ_LOG": (tmp / "calls.jsonl").as_posix(),
        }

    def __call__(self, *steps: str, **env: str) -> Run:
        log = Path(self.env["FAKE_AZ_LOG"])
        log.unlink(missing_ok=True)
        proc = subprocess.run(  # noqa: S603 - our own script, fixed arguments
            [str(BASH), SCRIPT.as_posix(), *steps],
            env={**os.environ, **self.env, **env},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return Run(proc.returncode, proc.stdout + proc.stderr, [json.loads(line) for line in lines])


@pytest.fixture
def deploy(tmp_path: Path) -> Deploy:
    return Deploy(tmp_path)


def test_first_run_provisions_storage(deploy: Deploy) -> None:
    run = deploy()
    assert run.code == 0, run.output
    assert len(run.created("storage", "account")) == 1
    assert [c[c.index("-n") + 1] for c in run.created("storage", "container")] == ["documents"]
    assert [c[c.index("-n") + 1] for c in run.created("storage", "queue")] == [
        "ingest-jobs",
        "ingest-poison",
    ]
    roles = [c[c.index("--role") + 1] for c in run.created("role", "assignment")]
    assert "Storage Blob Data Contributor" in roles and "Storage Queue Data Contributor" in roles
    account = run.created("storage", "account")[0]
    assert account[account.index("--allow-blob-public-access") + 1] == "false"


def test_second_run_changes_nothing(deploy: Deploy) -> None:
    assert deploy().code == 0
    again = deploy()
    assert again.code == 0, again.output
    assert again.mutations() == []


def test_only_the_named_steps_run(deploy: Deploy) -> None:
    run = deploy("providers")
    assert run.code == 0, run.output
    assert run.created("storage", "account") == []
    assert len(run.created("group")) == 1


def test_unknown_step_is_refused_before_any_call(deploy: Deploy) -> None:
    run = deploy("storage", "nonsense")
    assert run.code != 0 and "unknown step 'nonsense'" in run.output
    assert run.calls == []


@pytest.mark.parametrize("suffix", ["", "AB12", "x", "has-dash", "toolong123"])
def test_bad_suffix_is_refused(deploy: Deploy, suffix: str) -> None:
    deploy.config.write_text(f"SUFFIX={suffix}\n", encoding="utf-8")
    run = deploy()
    assert run.code != 0 and "SUFFIX" in run.output
    assert run.calls == []


def test_missing_config_is_refused(deploy: Deploy) -> None:
    deploy.config.unlink()
    run = deploy()
    assert run.code != 0 and "config.env.example" in run.output


def test_public_uploads_are_routed_to_the_ingest_queue(deploy: Deploy) -> None:
    run = deploy()
    assert run.code == 0, run.output
    [sub] = run.created("eventgrid", "event-subscription")
    assert sub[sub.index("--endpoint") + 1].endswith("/queueservices/default/queues/ingest-jobs")
    assert sub[sub.index("--included-event-types") + 1] == "Microsoft.Storage.BlobCreated"
    subject = sub[sub.index("--subject-begins-with") + 1]
    assert subject == "/blobServices/default/containers/documents/blobs/public/"


def test_check_eventgrid_finds_and_cleans_up_its_probe(deploy: Deploy) -> None:
    assert deploy().code == 0
    run = deploy("check-eventgrid")
    assert run.code == 0, run.output
    assert "the event arrived" in run.output
    deleted = [command(c) for c in run.calls if command(c)[-1] == "delete"]
    assert deleted == [["storage", "message", "delete"], ["storage", "blob", "delete"]]


def test_check_eventgrid_fails_without_the_subscription(deploy: Deploy) -> None:
    assert deploy("providers", "storage").code == 0
    run = deploy("check-eventgrid", RETRY_WAIT="0", PROBE_WAIT="0")
    assert run.code != 0 and "no event for public/_probe-" in run.output
    assert [command(c) for c in run.calls if command(c)[-1] == "delete"] == [
        ["storage", "blob", "delete"]
    ]


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


def test_cosmos_containers_are_the_repository_layout(deploy: Deploy) -> None:
    run = deploy()
    assert run.code == 0, run.output
    created = run.created("cosmosdb", "sql", "container")
    assert {flag(c, "-n"): flag(c, "--partition-key-path") for c in created} == CONTAINERS
    assert len(created) == len(CONTAINERS) == 6
    assert not any("--unique-key-policy" in c for c in created)


def test_cosmos_uses_the_free_tier_with_shared_throughput(deploy: Deploy) -> None:
    run = deploy("cosmos")
    assert run.code == 0, run.output
    [account] = run.created("cosmosdb")
    assert flag(account, "--enable-free-tier") == "true"
    [database] = run.created("cosmosdb", "sql", "database")
    assert flag(database, "--throughput") == "1000"


def test_cosmos_stops_when_the_free_tier_is_taken(deploy: Deploy) -> None:
    run = deploy("cosmos", FAKE_AZ_FREE_TIER_USED="someone-else")
    assert run.code != 0 and "already used by 'someone-else'" in run.output
    assert run.created("cosmosdb") == []


def test_cosmos_serverless_when_the_free_tier_is_off(deploy: Deploy) -> None:
    run = deploy("cosmos", COSMOS_FREE_TIER="false", FAKE_AZ_FREE_TIER_USED="someone-else")
    assert run.code == 0, run.output
    [account] = run.created("cosmosdb")
    assert flag(account, "--capabilities") == "EnableServerless"
    assert "--enable-free-tier" not in account
    [database] = run.created("cosmosdb", "sql", "database")
    assert "--throughput" not in database


def test_cosmos_refuses_a_changed_partition_key(deploy: Deploy) -> None:
    assert deploy("cosmos").code == 0
    state = json.loads(deploy.state.read_text(encoding="utf-8"))
    [key] = [
        k for k in state["resources"] if k.startswith("cosmosdb sql container|") and "=users" in k
    ]
    state["resources"][key]["pk"] = "/email"
    deploy.state.write_text(json.dumps(state), encoding="utf-8")
    run = deploy("cosmos")
    assert run.code != 0 and "partitioned by /email, not /id" in run.output
