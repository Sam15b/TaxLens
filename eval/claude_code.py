"""A judge for local evals that runs on your own Claude plan, through the Claude Code CLI.

    uv run python -m eval.run_eval --subset ci --claude-judge                    # Sonnet
    uv run python -m eval.run_eval --subset ci --claude-judge claude-haiku-5-5

It needs `claude` on the PATH, signed in with a Claude plan (run `claude` and use `/login`). Every
question is one `claude -p` call, counted against that plan's usage limits, so there is no API key
and no daily request quota like Groq's. It is for your own machine: CI keeps JUDGE_PROVIDER, and
the app never uses it, because a personal plan is not for serving other people's requests.
"""

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any

DEFAULT_MODEL = "claude-sonnet-5-6"
TIMEOUT_SECONDS = 180
SYSTEM = "You grade answers. Follow the request and reply with only the JSON it asks for."
# With one of these set, Claude Code would bill an API account instead of using the plan.
API_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


class ClaudeCodeError(RuntimeError):
    """The CLI is missing, not signed in, over its usage limit, or gave no usable reply."""


class ClaudeCodeJudge:
    """``invoke(prompt) -> reply text``, the part of a chat model that the judge uses."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        path = shutil.which("claude")
        if path is None:
            raise ClaudeCodeError("`claude` is not on the PATH: install Claude Code and sign in")
        self.model = model
        self.command = [
            path,
            "-p",
            *("--model", model),
            *("--effort", "low"),
            *("--system-prompt", SYSTEM),
            *("--tools", ""),  # text in, text out: it can't read files or run anything
            "--safe-mode",  # no CLAUDE.md, hooks, plugins or MCP servers: same judge for everyone
            "--strict-mcp-config",
            "--no-session-persistence",
            *("--output-format", "json"),
        ]

    def invoke(self, prompt: str) -> str:
        env = {k: v for k, v in os.environ.items() if k not in API_CREDENTIALS}
        try:
            done = subprocess.run(  # noqa: S603 - fixed arguments; the prompt goes in on stdin
                self.command,
                input=prompt,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT_SECONDS,
                env=env,
                cwd=tempfile.gettempdir(),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCodeError(f"no reply from claude in {TIMEOUT_SECONDS} s") from exc
        reply = _parse(done.stdout)
        if done.returncode != 0 or reply.get("is_error") or not reply.get("result"):
            detail = reply.get("result") or done.stderr or done.stdout or "no output"
            raise ClaudeCodeError(f"claude failed (exit {done.returncode}): {str(detail)[:300]}")
        return str(reply["result"])


def _parse(stdout: str) -> dict[str, Any]:
    try:
        reply = json.loads(stdout)
    except json.JSONDecodeError:
        return {}
    return reply if isinstance(reply, dict) else {}
