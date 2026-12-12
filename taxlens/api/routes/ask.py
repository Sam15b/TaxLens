"""``POST /ask``: a cited answer from the indexed corpus (docs/05-api-reference.md § 5.4).

Needs the ``ask`` scope. The public corpus is always searched; with an ``X-Workspace-Id`` header
the caller's workspace is searched too, after checking that they are a member of it. No other
namespace is ever queried, and each citation says which workspace its source came from.

Audited as ``ask`` (filed under the workspace, or ``public`` without one), or as
``refused_injection`` when the input guard refuses the question.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Security

from taxlens.agent.citations import is_not_found
from taxlens.agent.graph import answer_question
from taxlens.agent.nodes.guards import INJECTION_REASON
from taxlens.agent.nodes.qa import search_workspaces
from taxlens.agent.prompts import PROMPT_VERSION
from taxlens.api.deps import CurrentUser, audit_event, get_current_user, get_optional_workspace
from taxlens.api.middleware import current_request_id
from taxlens.api.ratelimit import limiter, per_minute
from taxlens.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    ErrorResponse,
    TaxResultOut,
)
from taxlens.config import settings
from taxlens.llm.providers import model_name
from taxlens.observability.tracing import current_trace_id, request_span
from taxlens.security.audit import AuditRecord, request_hash
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

router = APIRouter(tags=["ask"])


def to_response(result: dict[str, Any], trace_id: str | None = None) -> AskResponse:
    answer = result.get("answer", "")
    route = result.get("route", "qa")
    citations = [CitationOut.model_validate(c) for c in result.get("citations") or []]
    raw = result.get("calculation")
    calculation = TaxResultOut.model_validate(raw) if raw is not None else None
    if route == "calc":
        found = calculation is not None
    else:
        found = route == "qa" and bool(citations) and not is_not_found(answer)
    return AskResponse(
        answer=answer,
        route=route if route in ("qa", "calc", "refuse") else "qa",
        citations=citations,
        found=found,
        prompt_version=PROMPT_VERSION,
        model=model_name(),
        calculation=calculation,
        trace_id=trace_id,
    )


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `ask` scope, or not a member"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Over the rate limit; see `Retry-After`"},
        503: {"model": ErrorResponse, "description": "No LLM provider available"},
    },
)
@limiter.limit(lambda: per_minute(settings.rate_limit_ask))
def ask(
    request: Request,
    req: AskRequest,
    audit: Annotated[AuditRecord, Depends(audit_event("ask"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])],
    workspace_id: Annotated[str | None, Security(get_optional_workspace, scopes=["ask"])],
) -> AskResponse:
    audit.workspace_id = workspace_id or PUBLIC_WORKSPACE_ID
    audit.prompt_version = PROMPT_VERSION
    audit.model = model_name()
    workspace_ids = search_workspaces(workspace_id)
    with request_span(
        "ask", prompt_version=PROMPT_VERSION, request_id=current_request_id() or ""
    ) as span:
        result = answer_question(
            req.question,
            workspace_ids=workspace_ids,
            filters=req.filters.to_search_filters() if req.filters else None,
            top_k=req.top_k,
        )
        span.set_attribute("route", result.get("route", "qa"))
        trace_id = current_trace_id()  # None when tracing is off
    response = to_response(result, trace_id)
    _fill_audit(audit, result, response)
    return response


def _fill_audit(audit: AuditRecord, result: dict[str, Any], response: AskResponse) -> None:
    if masked := result.get("masked_question"):
        audit.request_hash = request_hash(masked)
    audit.route = response.route
    audit.trace_id = response.trace_id
    audit.pii_entity_counts = dict(result.get("pii_entity_counts") or {})
    audit.prompt_tokens = result.get("prompt_tokens")
    audit.completion_tokens = result.get("completion_tokens")
    if response.route == "refuse":
        audit.outcome = "refused"
        if result.get("route_reason") == INJECTION_REASON:
            audit.action = "refused_injection"
    elif not response.found:
        audit.outcome = "not_found"
