"""scripts/smoke.sh in its deployed-revision mode (SMOKE_TOKEN set), against a local fake API.

This is what CI's smoke job runs after a deploy: a broken /ready must fail it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.unit.test_deploy_script import find_bash

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "smoke.sh"
BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")
TOKEN = "smoke-token-for-tests"


@dataclass
class FakeApi:
    ready_status: int = 200
    ask_status: int = 200
    seen: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)


@pytest.fixture
def api() -> Iterator[tuple[FakeApi, str]]:
    state = FakeApi()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def reply(self, status: int, body: object) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            state.seen.append(("GET", self.path, dict(self.headers)))
            if self.path == "/ready":
                ok = state.ready_status == 200
                body = {"status": "ready" if ok else "not_ready", "failing": [] if ok else ["blob"]}
                self.reply(state.ready_status, body)
            elif self.path == "/health":
                self.reply(200, {"status": "ok"})
            else:
                self.reply(404, {})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            state.seen.append(("POST", self.path, dict(self.headers)))
            if self.path == "/ask" and self.headers.get("Authorization") == f"Bearer {TOKEN}":
                self.reply(state.ask_status, {"answer": "10%", "route": "qa"})
            else:
                self.reply(401, {"error": {"code": "unauthorized"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def run(url: str, **env: str) -> subprocess.CompletedProcess[bytes]:
    assert BASH is not None
    full = {
        **os.environ,
        "API_URL": url,
        "SMOKE_TOKEN": TOKEN,
        "READY_TIMEOUT": "6",
        "PYTHON": Path(sys.executable).as_posix(),
        **env,
    }
    # our own script, fixed arguments
    return subprocess.run([BASH, str(SCRIPT)], env=full, capture_output=True, timeout=60)  # noqa: S603


def test_passes_against_a_healthy_revision(api: tuple[FakeApi, str]) -> None:
    state, url = api
    result = run(url)
    out = result.stdout.decode()
    assert result.returncode == 0, result.stderr.decode()
    assert "GET /ready" in out and "GET /health" in out and "POST /ask (route qa)" in out
    assert "SMOKE PASSED" in out
    ask = [headers for method, path, headers in state.seen if (method, path) == ("POST", "/ask")]
    assert len(ask) == 1
    assert "X-Workspace-Id" not in ask[0]  # the public corpus only: the token has no workspace
    assert [(m, p) for m, p, _ in state.seen if m == "POST"] == [("POST", "/ask")]  # writes nothing


def test_a_broken_ready_fails_the_job(api: tuple[FakeApi, str]) -> None:
    state, url = api
    state.ready_status = 503
    result = run(url)
    err = result.stderr.decode()
    assert result.returncode != 0
    assert "not ready within 6s" in err and "blob" in err  # names the failing check
    assert not any(path == "/ask" for _, path, _ in state.seen)


def test_a_failing_ask_fails_the_job(api: tuple[FakeApi, str]) -> None:
    state, url = api
    state.ask_status = 503
    result = run(url)
    assert result.returncode != 0
    assert "POST /ask -> HTTP 503" in result.stderr.decode()


def test_a_wrong_token_fails_the_job(api: tuple[FakeApi, str]) -> None:
    _, url = api
    result = run(url, SMOKE_TOKEN="not-the-token")
    assert result.returncode != 0
    assert "POST /ask -> HTTP 401" in result.stderr.decode()
