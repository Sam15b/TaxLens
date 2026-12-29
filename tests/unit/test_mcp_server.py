"""The MCP server: its tools called through a real MCP client session, with the API mocked
(``httpx.MockTransport``), then against the real app in process, then as a stdio subprocess."""

import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TextIO

import httpx
import httpx2
import pytest
import yaml
from fastapi import FastAPI
from mcp import Client, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import SecretStr

from taxlens.agent.graph import get_graph
from taxlens.config import McpSettings, McpTransportSettings
from taxlens.mcp_server import server
from taxlens.mcp_server.server import build_http_app, build_server
from taxlens.security.auth import create_access_token
from taxlens.storage.models import User
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "service-token-for-tests"
TOOLS = {"ask_tax_question", "redact_pii", "compute_income_tax", "review_document"}
ENV_NAMES = ("TAXLENS_API_URL", "TAXLENS_SERVICE_TOKEN", "TAXLENS_WORKSPACE_ID")
MCP_TOKEN = "mcp-endpoint-token-for-tests-0123456789"


def settings(token: str = TOKEN, workspace_id: str | None = "ws-a") -> McpSettings:
    return McpSettings(
        _env_file=None,  # type: ignore[call-arg]
        api_url="http://api.test",  # type: ignore[arg-type]
        service_token=SecretStr(token),
        workspace_id=workspace_id,
    )


class Api:
    """A fake TaxLens API: records the requests and gives each one the same reply."""

    def __init__(self, reply: Callable[[httpx.Request], httpx.Response] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.reply = reply or (lambda _: httpx.Response(200, json={"ok": True}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)


async def call(
    api: Api, tool: str, arguments: dict[str, Any], config: McpSettings | None = None
) -> Any:
    async with Client(build_server(config or settings(), httpx.MockTransport(api))) as client:
        return await client.call_tool(tool, arguments)


async def error_text(api: Api, tool: str = "redact_pii", **arguments: Any) -> str:
    result = await call(api, tool, arguments or {"text": "x"})
    assert result.is_error
    text: str = result.content[0].text
    assert "Traceback" not in text and TOKEN not in text
    return text


# ── what the agent sees ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_four_read_only_tools_with_every_parameter_described() -> None:
    async with Client(build_server(settings())) as client:
        tools = (await client.list_tools()).tools
        assert client.instructions and "redact_pii" in client.instructions
    assert {t.name for t in tools} == TOOLS
    for tool in tools:
        assert tool.annotations and tool.annotations.read_only_hint
        assert tool.description and len(tool.description) > 100
        for name, schema in tool.input_schema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name} has no description"


def test_the_act_choices_are_the_corpus_acts() -> None:
    raw = yaml.safe_load((ROOT / "data" / "sources.yaml").read_text(encoding="utf-8"))
    sources = raw["sources"] if isinstance(raw, dict) else raw
    assert set(server.Act.__args__) == {s["act"] for s in sources}  # type: ignore[attr-defined]


# ── requests ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "path", "body", "workspace"),
    [
        (
            "ask_tax_question",
            {"question": "TDS on fees?"},
            "/ask",
            {"question": "TDS on fees?"},
            "ws-a",
        ),
        (
            "ask_tax_question",
            {"question": "TDS on fees?", "act": "Income-tax Act, 1961"},
            "/ask",
            {"question": "TDS on fees?", "filters": {"act": "Income-tax Act, 1961"}},
            "ws-a",
        ),
        (
            "redact_pii",
            {"text": "PAN AAAPZ1234C"},
            "/redact",
            {"text": "PAN AAAPZ1234C", "mode": "placeholder"},
            None,
        ),
        (
            "compute_income_tax",
            {"gross_income": 1_000_000, "regime": "old", "deductions": {"80C": 150_000}},
            "/calculate",
            {
                "gross_income": 1_000_000,
                "regime": "old",
                "tax_year": "2025-26",
                "is_salaried": True,
                "deductions": {"80C": 150_000},
            },
            None,
        ),
        (
            "review_document",
            {"document_id": "doc-1", "focus": "the TDS rate"},
            "/review",
            {"document_id": "doc-1", "focus": "the TDS rate"},
            "ws-a",
        ),
    ],
)
async def test_each_tool_is_one_authenticated_call(
    tool: str, arguments: dict[str, Any], path: str, body: dict[str, Any], workspace: str | None
) -> None:
    api = Api()
    result = await call(api, tool, arguments)
    assert not result.is_error and result.structured_content == {"ok": True}
    [request] = api.requests
    assert (request.method, request.url.path) == ("POST", path)
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert request.headers.get("X-Workspace-Id") == workspace
    assert json.loads(request.content) == body


@pytest.mark.asyncio
async def test_without_a_workspace_only_the_public_corpus_is_asked() -> None:
    api, config = Api(), settings(workspace_id=None)
    await call(api, "ask_tax_question", {"question": "TDS on fees?"}, config)
    assert "X-Workspace-Id" not in api.requests[0].headers
    result = await call(api, "review_document", {"document_id": "doc-1"}, config)
    assert result.is_error and "TAXLENS_WORKSPACE_ID" in result.content[0].text
    assert len(api.requests) == 1  # the review never left


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("ask_tax_question", {"question": "hi"}),
        ("ask_tax_question", {"question": "TDS on fees?", "act": "Finance Act"}),
        ("compute_income_tax", {"gross_income": -1}),
        ("compute_income_tax", {}),
    ],
)
async def test_invalid_arguments_never_reach_the_api(tool: str, arguments: dict[str, Any]) -> None:
    api = Api()
    assert (await call(api, tool, arguments)).is_error
    assert api.requests == []


# ── failures ─────────────────────────────────────────────────────────────────


def envelope(status: int, code: str, **headers: str) -> Api:
    body = {"error": {"code": code, "message": "The reason", "request_id": "req-1"}}
    return Api(lambda _: httpx.Response(status, json=body, headers=headers))


@pytest.mark.asyncio
async def test_an_api_error_keeps_its_code_reason_and_request_id() -> None:
    text = await error_text(envelope(409, "not_indexed"), "review_document", document_id="d")
    assert "not_indexed (HTTP 409): The reason" in text and "req-1" in text


@pytest.mark.asyncio
async def test_a_rate_limit_says_when_to_retry() -> None:
    text = await error_text(envelope(429, "rate_limited", **{"Retry-After": "12"}))
    assert "rate_limited" in text and "Retry after 12 seconds" in text


@pytest.mark.asyncio
async def test_an_expired_token_is_the_operators_problem() -> None:
    assert "TAXLENS_SERVICE_TOKEN" in await error_text(envelope(401, "invalid_token"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(502, text="<html>secret stack</html>"), "http_error (HTTP 502)"),
        (httpx.Response(500, json=["x"]), "http_error (HTTP 500)"),
        (httpx.Response(307, headers={"Location": "http://evil.test"}), "http_error (HTTP 307)"),
        (httpx.Response(200, text="<html>hello</html>"), "bad_response"),
        (httpx.Response(200, json=[1]), "bad_response"),
    ],
)
async def test_an_answer_that_is_not_the_apis(response: httpx.Response, expected: str) -> None:
    api = Api(lambda _: response)
    text = await error_text(api)
    assert expected in text and "html" not in text
    assert len(api.requests) == 1  # a redirect is not followed with the token


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError("refused"), "api_unreachable"),
        (httpx.ConnectTimeout("slow"), "api_unreachable"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.LocalProtocolError(f"Illegal header value b'Bearer {TOKEN}'"), "api_unreachable"),
    ],
)
async def test_a_failed_connection_is_a_tool_error(failure: httpx.HTTPError, expected: str) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise failure

    assert expected in await error_text(Api(fail))


# ── through the real API ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_end_to_end_as_a_service_user(
    api_app: FastAPI, make_user: Callable[..., User], monkeypatch: pytest.MonkeyPatch
) -> None:
    scopes = ["ask", "redact", "review"]  # what create_user.py --service gives
    user = make_user("mcp@example.com", scopes=scopes, workspaces=("ws-a",))
    config = settings(create_access_token(user.id, scopes, ["ws-a"]))
    store = FakeVectorStore()
    store.upsert(corpus_chunks())
    get_graph.cache_clear()
    wire_qa(monkeypatch, store, ScriptedChatModel("Section 194J requires TDS at 10% [S1]."))

    async with Client(build_server(config, httpx.ASGITransport(app=api_app))) as client:
        answer = await client.call_tool("ask_tax_question", {"question": "TDS on fees?"})
        masked = await client.call_tool("redact_pii", {"text": "PAN AAAPZ1234C"})
        tax = await client.call_tool("compute_income_tax", {"gross_income": 1_400_000})
        review = await client.call_tool("review_document", {"document_id": "missing"})
        year = await client.call_tool(
            "compute_income_tax", {"gross_income": 1, "tax_year": "2019-20"}
        )

    assert answer.structured_content["found"] is True
    assert answer.structured_content["citations"][0]["ref"] == "S1"
    assert masked.structured_content["redacted_text"] == "PAN <IN_PAN_1>"
    assert tax.structured_content["total_tax"] == 81_900
    assert review.is_error and "not_found (HTTP 404)" in review.content[0].text
    assert year.is_error and "unsupported_tax_year" in year.content[0].text


# ── streamable HTTP ──────────────────────────────────────────────────────────


def http_settings(**values: Any) -> McpTransportSettings:
    values = {"transport": "streamable-http", "auth_token": SecretStr(MCP_TOKEN)} | values
    return McpTransportSettings(_env_file=None, **values)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp", "/", "/anything"])
@pytest.mark.parametrize(
    "authorization",
    [None, "", "Bearer", "Bearer ", "Bearer wrong", f"Basic {MCP_TOKEN}", f"Bearer {TOKEN}", "é"],
)
async def test_http_without_the_right_token_is_refused(
    path: str, authorization: str | None
) -> None:
    api = Api()
    app = build_http_app(build_server(settings(), httpx.MockTransport(api)), http_settings())
    headers = {} if authorization is None else {"Authorization": authorization.encode()}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8090") as client:
        response = await client.post(path, json={"jsonrpc": "2.0"}, headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert api.requests == []


@pytest.mark.asyncio
async def test_http_with_the_token_serves_the_tools() -> None:
    api = Api()
    server_ = build_server(settings(), httpx.MockTransport(api))
    app = build_http_app(server_, http_settings())
    async with (
        server_.session_manager.run(),  # what uvicorn's lifespan does
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            headers={"Authorization": f"Bearer {MCP_TOKEN}"},
        ) as http,
        Client(streamable_http_client("http://localhost:8090/mcp", http_client=http)) as client,
    ):
        assert {t.name for t in (await client.list_tools()).tools} == TOOLS
        result = await client.call_tool("redact_pii", {"text": "PAN AAAPZ1234C"})
    assert result.structured_content == {"ok": True}
    # the API gets the service token, never the client's
    assert api.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize("token", ["", "short"])
def test_http_does_not_start_without_a_strong_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    token: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TAXLENS_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("MCP_TRANSPORT", "streamable-http")
    monkeypatch.setenv("MCP_AUTH_TOKEN", token)
    assert server.main() == 1
    assert "MCP_AUTH_TOKEN" in capsys.readouterr().err


# ── the process ──────────────────────────────────────────────────────────────


@pytest.fixture
def devnull() -> Iterator[TextIO]:
    with open(os.devnull, "w") as f:
        yield f


@pytest.mark.asyncio
async def test_it_runs_as_a_stdio_subprocess(devnull: TextIO) -> None:
    """A clean stdout is the protocol: anything else printed there would break this session."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "taxlens.mcp_server.server"],
        cwd=str(ROOT),
        env={
            "TAXLENS_SERVICE_TOKEN": TOKEN,
            "TAXLENS_API_URL": "http://127.0.0.1:9",  # the discard port: nothing listens
        },
    )
    async with Client(stdio_client(params, errlog=devnull)) as client:
        assert {t.name for t in (await client.list_tools()).tools} == TOOLS
        result = await client.call_tool("redact_pii", {"text": "x"})
    assert result.is_error and "api_unreachable" in result.content[0].text


def test_a_missing_token_is_one_clear_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # away from a developer's .env
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TAXLENS_SERVICE_TOKEN", "")  # as copied from .env.example
    assert server.main() == 1
    out, err = capsys.readouterr()
    assert out == "" and "TAXLENS_SERVICE_TOKEN: Field required" in err


def test_a_rejected_setting_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TAXLENS_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("TAXLENS_API_URL", TOKEN)  # pasted into the wrong variable
    assert server.main() == 1
    err = capsys.readouterr().err
    assert "TAXLENS_API_URL" in err and TOKEN not in err
