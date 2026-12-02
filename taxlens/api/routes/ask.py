"""``POST /ask``: a cited answer from the indexed corpus (docs/05-api-reference.md § 5.4).

Needs the ``ask`` scope. The public corpus is always searched; with an ``X-Workspace-Id`` header
the caller's workspace is searched too, after checking that they are a member of it.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Security

from taxlens.agent.citations import is_not_found
from taxlens.agent.graph import answer_question
from taxlens.agent.prompts import PROMPT_VERSION
from taxlens.api.deps import CurrentUser, get_current_user, get_optional_workspace
from taxlens.api.middleware import current_request_id
from taxlens.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    ErrorResponse,
    TaxResultOut,
)
from taxlens.llm.providers import model_name
from taxlens.observability.tracing import current_trace_id, request_span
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
        503: {"model": ErrorResponse, "description": "No LLM provider available"},
    },
)
def ask(
    req: AskRequest,
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])],
    workspace_id: Annotated[str | None, Security(get_optional_workspace, scopes=["ask"])],
) -> AskResponse:
    workspace_ids = [PUBLIC_WORKSPACE_ID]
    if workspace_id is not None and workspace_id != PUBLIC_WORKSPACE_ID:
        workspace_ids.append(workspace_id)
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
    return to_response(result, trace_id)
