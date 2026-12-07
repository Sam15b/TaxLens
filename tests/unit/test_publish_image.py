"""scripts/publish_image.ps1 in -DryRun mode: the docker commands it would run, and that the token
stays off every command line. A real push needs Docker and a GHCR token (done by hand)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "publish_image.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell")
TOKEN = "ghp_not-a-real-token-0123456789"

pytestmark = pytest.mark.skipif(SHELL is None, reason="needs PowerShell")


def publish(*args: str) -> list[str]:
    proc = subprocess.run(  # noqa: S603 - our own script, fixed arguments
        [str(SHELL), "-NoProfile", "-NonInteractive", "-File", str(SCRIPT), "-DryRun", *args],
        env={**os.environ, "GHCR_TOKEN": TOKEN},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert TOKEN not in proc.stdout + proc.stderr
    return proc.stdout.splitlines()


def docker_calls(lines: list[str]) -> list[list[str]]:
    return [line.split()[1:] for line in lines if line.startswith("docker ")]


def test_builds_logs_in_with_stdin_and_pushes_the_lowercase_image() -> None:
    calls = docker_calls(publish("-Owner", "Sam15b", "-Tag", "manual-7"))
    build, login, push = calls
    assert build[0] == "build"
    assert build[build.index("-t") + 1] == "ghcr.io/sam15b/taxlens:manual-7"
    assert "org.opencontainers.image.source=https://github.com/Sam15b/TaxLens" in build
    assert Path(build[-1]).resolve() == ROOT
    assert login == ["login", "ghcr.io", "--username", "Sam15b", "--password-stdin"]
    assert push == ["push", "ghcr.io/sam15b/taxlens:manual-7"]


def test_no_push_only_builds() -> None:
    calls = docker_calls(publish("-NoPush"))
    assert [c[0] for c in calls] == ["build"]
    assert "ghcr.io/sam15b/taxlens:manual-1" in calls[0]
