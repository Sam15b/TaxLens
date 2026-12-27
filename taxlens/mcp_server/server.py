"""MCP server exposing TaxLens tools: a thin client of the REST API (docs/09 § 9.3).

    uv run python -m taxlens.mcp_server.server

Every tool is one HTTP call made with a service account's token, so auth, workspace checks, PII
masking, rate limits and the audit log apply exactly as they do to any other caller. Nothing here
touches the data directly (ADR-7).

The settings are ``TAXLENS_API_URL``, ``TAXLENS_SERVICE_TOKEN`` and ``TAXLENS_WORKSPACE_ID``. The
tool docstrings and parameter descriptions are what the calling agent reads to choose a tool, so
write them for it.

``MCP_TRANSPORT`` picks how clients connect: ``stdio`` (default), where stdout carries the protocol,
so never print to it (logs go to stderr), or ``streamable-http`` on ``MCP_HOST``:``MCP_PORT``
``/mcp``, where every request must carry ``MCP_AUTH_TOKEN``.
"""

import secrets
import sys
from typing import Annotated, Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from taxlens import __version__
from taxlens.config import McpSettings, McpTransportSettings

# An answer or a review is several LLM calls, each of which may be retried or fall back.
TIMEOUT = httpx.Timeout(180.0, connect=10.0)

INSTRUCTIONS = """\
Tools for Indian tax law. Answers cite their sources as [S1], [S2]...; keep those references and
the disclaimer when you quote one. If `found` is false, the corpus has no answer: say so rather
than filling the gap yourself. If a text holds personal data, call redact_pii on it first and use
the masked text from then on."""

READ_ONLY = ToolAnnotations(read_only_hint=True)

# The exact `act` values in the corpus (data/sources.yaml): the filter is an equality match.
Act = Literal["Income-tax Act, 1961", "Income-tax Act, 2025", "CGST Act, 2017"]


def _error_text(response: httpx.Response) -> str:
    """One line the agent can act on, from the API's error envelope (which never repeats the
    rejected input)."""
    try:
        error = response.json()["error"]
        code, message, request_id = error["code"], error["message"], error.get("request_id")
    except (ValueError, KeyError, TypeError, AttributeError):  # e.g. a proxy's HTML error page
        code, message, request_id = "http_error", "unexpected response from the API", None
    text = f"{code} (HTTP {response.status_code}): {message}"
    if response.status_code == 401:
        text += ". The operator must renew TAXLENS_SERVICE_TOKEN; retrying won't help"
    if retry_after := response.headers.get("Retry-After"):
        text += f". Retry after {retry_after} seconds"
    return f"{text} [request_id: {request_id}]" if request_id else text


class TaxLensApi:
    """Calls the REST API as the service account. Every failure is a ``ToolError``, which reaches
    the agent as an error result with this text, never as a traceback."""

    def __init__(
        self, settings: McpSettings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._base_url = str(settings.api_url)
        self._headers = {
            "Authorization": f"Bearer {settings.service_token.get_secret_value().strip()}"
        }
        self.workspace_id = settings.workspace_id
        self._transport = transport  # tests pass a MockTransport

    async def post(
        self, path: str, body: dict[str, Any], *, in_workspace: bool = False
    ) -> dict[str, Any]:
        headers = dict(self._headers)
        if in_workspace and self.workspace_id:
            headers["X-Workspace-Id"] = self.workspace_id
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url, timeout=TIMEOUT, transport=self._transport
            ) as client:
                response = await client.post(path, json=body, headers=headers)
        except httpx.ConnectTimeout:
            raise ToolError("api_unreachable: no connection to the TaxLens API") from None
        except httpx.TimeoutException:
            raise ToolError("timeout: the TaxLens API took too long; try again") from None
        except httpx.HTTPError as exc:  # its text may quote a header, so only the type is given
            raise ToolError(
                f"api_unreachable: the request to TAXLENS_API_URL failed ({type(exc).__name__})"
            ) from None
        if not response.is_success:
            raise ToolError(_error_text(response))
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise ToolError("bad_response: TAXLENS_API_URL doesn't look like a TaxLens API")
        return data


def build_server(
    settings: McpSettings, transport: httpx.AsyncBaseTransport | None = None
) -> MCPServer:
    api = TaxLensApi(settings, transport)
    mcp = MCPServer("taxlens", version=__version__, instructions=INSTRUCTIONS)

    @mcp.tool(title="Ask a tax question", annotations=READ_ONLY)
    async def ask_tax_question(
        question: Annotated[
            str,
            Field(
                min_length=3,
                max_length=2000,
                description="One self-contained question; earlier turns are not remembered",
            ),
        ],
        act: Annotated[
            Act | None,
            Field(description="Search only this Act's documents. Leave out if unsure"),
        ] = None,
    ) -> dict[str, Any]:
        """Answer a question about Indian tax law from the Income-tax Acts (1961 and 2025), the
        CGST Act, CBDT circulars and GST notifications, plus the workspace's own documents.

        Returns `answer` with references like [S1], the `citations` they point to (title, section,
        page, URL), and `found`: false means the sources hold no answer. To compute the tax on a
        known income use compute_income_tax instead."""
        body: dict[str, Any] = {"question": question}
        if act:
            body["filters"] = {"act": act}
        return await api.post("/ask", body, in_workspace=True)

    @mcp.tool(title="Mask personal data", annotations=READ_ONLY)
    async def redact_pii(
        text: Annotated[str, Field(max_length=100_000, description="The text to mask")],
        mode: Annotated[
            Literal["placeholder", "mask", "remove"],
            Field(description="placeholder: <IN_PAN_1>; mask: ABCPK****F; remove: delete it"),
        ] = "placeholder",
    ) -> dict[str, Any]:
        """Mask Indian personal data in a text: names, PAN, Aadhaar, GSTIN, phone, email, bank
        account and IFSC. No LLM sees the text and it is not stored.

        Returns `redacted_text`, and `entities` with each one's type and its position in the
        original text. Detection is automatic and can miss things, names above all."""
        return await api.post("/redact", {"text": text, "mode": mode})

    @mcp.tool(title="Compute income tax", annotations=READ_ONLY)
    async def compute_income_tax(
        gross_income: Annotated[
            float,
            Field(ge=0, description="Total annual income in rupees: 14 lakh is 1400000"),
        ],
        regime: Annotated[
            Literal["new", "old"], Field(description="new is the default regime (s. 115BAC)")
        ] = "new",
        tax_year: Annotated[
            str, Field(pattern=r"^\d{4}-\d{2}$", description="Financial year, e.g. 2025-26")
        ] = "2025-26",
        is_salaried: Annotated[
            bool, Field(description="Salary or pension income gets the standard deduction")
        ] = True,
        deductions: Annotated[
            dict[str, float] | None,
            Field(
                description="Old regime only: rupees per section, with the keys 80C and 80D_self "
                "for those two (their legal caps are applied; any other key counts in full)"
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Compute a resident individual's Indian income tax from the slab rules, exactly and
        without an LLM. Ask the user for the annual income if you don't know it; never guess it.

        Returns `total_tax` in rupees with the slab-by-slab `breakdown`, and `basis`, which says
        what the figure leaves out (surcharge above 50 lakh, capital gains): pass that on."""
        body = {
            "gross_income": gross_income,
            "regime": regime,
            "tax_year": tax_year,
            "is_salaried": is_salaried,
            "deductions": deductions or {},
        }
        return await api.post("/calculate", body)

    @mcp.tool(title="Review a document", annotations=READ_ONLY)
    async def review_document(
        document_id: Annotated[
            str,
            Field(min_length=1, max_length=64, description="The id POST /ingest returned"),
        ],
        focus: Annotated[
            str | None,
            Field(
                min_length=3,
                max_length=1000,
                description="What to check, e.g. whether the TDS rate is right. Optional",
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Review a client document (TDS certificate, notice, invoice, agreement...) that is
        already uploaded to the workspace and indexed. This tool cannot upload one.

        Returns a `summary` and `findings`, most severe first, each citing the tax provisions in
        `citations`. Personal data stays masked as placeholders like <IN_PAN_1>. A `not_indexed`
        error means indexing is still running, or failed."""
        if not api.workspace_id:
            raise ToolError("no_workspace: the operator must set TAXLENS_WORKSPACE_ID to review")
        body = {"document_id": document_id, "focus": focus}
        return await api.post("/review", body, in_workspace=True)

    return mcp


class RequireBearerToken:
    """Refuses any request without the right token before the MCP app sees it, whatever the path.

    One shared secret for one service user, so not the SDK's ``token_verifier``: that one is for
    OAuth and needs an authorization server to point clients to.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._expected = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self._authorized(scope):
            await self.app(scope, receive, send)
            return
        response = JSONResponse(
            {"error": "invalid_token"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
        )
        await response(scope, receive, send)

    def _authorized(self, scope: Scope) -> bool:
        if scope["type"] != "http":
            return False
        scheme, _, token = Headers(scope=scope).get("authorization", "").partition(" ")
        # compared as bytes, in constant time (a non-ASCII str would raise)
        return scheme.lower() == "bearer" and secrets.compare_digest(
            token.strip().encode(), self._expected
        )


def build_http_app(server: MCPServer, config: McpTransportSettings) -> ASGIApp:
    """The server at ``/mcp``, behind the token. Stateless: each tool is one call, so there is no
    session to keep. On a loopback host the SDK also checks the Host header."""
    if config.auth_token is None:  # the settings already require it: never serve an open endpoint
        raise ValueError("MCP_AUTH_TOKEN is required")
    app = server.streamable_http_app(stateless_http=True, host=config.host)
    return RequireBearerToken(app, config.auth_token.get_secret_value().strip())


def main() -> int:
    try:
        transport = McpTransportSettings()
        settings = McpSettings()  # type: ignore[call-arg]  # read from the environment
    except ValidationError as exc:
        # Names and reasons only: pydantic's own message would print the rejected values.
        prefix = "MCP" if exc.title == McpTransportSettings.__name__ else "TAXLENS"
        for error in exc.errors():
            name = "_".join([prefix, *map(str, error["loc"])]).upper()
            print(f"error: {name}: {error['msg']}", file=sys.stderr)
        print("See docs/09-extensions.md, section 9.3", file=sys.stderr)
        return 1
    server = build_server(settings)
    if transport.transport == "stdio":
        server.run("stdio")
    else:
        import uvicorn

        uvicorn.run(build_http_app(server, transport), host=transport.host, port=transport.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
