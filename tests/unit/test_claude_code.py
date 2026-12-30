"""The Claude Code judge, with subprocess faked: no CLI, account or network needed."""

import json
import subprocess
from typing import Any

import pytest

from eval import claude_code
from eval.claude_code import ClaudeCodeError, ClaudeCodeJudge


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What the fake CLI was called with; ``answer`` sets its reply."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(claude_code.shutil, "which", lambda _: "/bin/claude")
    return seen


def answer(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], stdout: str, code: int = 0
) -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, code, stdout, "")

    monkeypatch.setattr(claude_code.subprocess, "run", run)


def test_the_prompt_goes_in_on_stdin_and_the_reply_comes_back(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    answer(monkeypatch, calls, json.dumps({"is_error": False, "result": '{"score": 1}'}))
    assert ClaudeCodeJudge("claude-haiku-5-5").invoke("grade ₹50,000") == '{"score": 1}'
    command = calls[0]["command"]
    assert calls[0]["input"] == "grade ₹50,000" and "grade ₹50,000" not in command
    assert command[command.index("--model") + 1] == "claude-haiku-5-5"
    assert command[command.index("--tools") + 1] == ""  # the judge can't touch the machine
    assert "--safe-mode" in command


def test_it_uses_the_plan_not_an_api_key(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test")
    monkeypatch.setenv("TAXLENS_TEST_KEPT", "1")
    answer(monkeypatch, calls, json.dumps({"result": "ok"}))
    ClaudeCodeJudge().invoke("x")
    env = calls[0]["env"]
    assert not set(claude_code.API_CREDENTIALS) & set(env) and env["TAXLENS_TEST_KEPT"] == "1"


@pytest.mark.parametrize(
    ("stdout", "code", "message"),
    [
        (json.dumps({"is_error": True, "result": "usage limit reached"}), 1, "usage limit"),
        (json.dumps({"is_error": True, "result": "usage limit reached"}), 0, "usage limit"),
        ("not json", 1, "not json"),
        ("", 0, "no output"),
    ],
)
def test_a_failed_call_raises(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    stdout: str,
    code: int,
    message: str,
) -> None:
    answer(monkeypatch, calls, stdout, code)
    with pytest.raises(ClaudeCodeError, match=message):
        ClaudeCodeJudge().invoke("x")


def test_a_hung_call_raises(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    def run(command: list[str], **_: Any) -> None:
        raise subprocess.TimeoutExpired(command, 180)

    monkeypatch.setattr(claude_code.subprocess, "run", run)
    with pytest.raises(ClaudeCodeError, match="no reply"):
        ClaudeCodeJudge().invoke("x")


def test_without_the_cli_it_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code.shutil, "which", lambda _: None)
    with pytest.raises(ClaudeCodeError, match="install Claude Code"):
        ClaudeCodeJudge()
