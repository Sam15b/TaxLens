"""``POST /review``: cited findings on an indexed client document (docs/05-api-reference.md § 5.5).

Needs the ``review`` scope and an ``X-Workspace-Id`` the caller is a member of; the document must
be in that workspace (else 404) and ``indexed``, with every chunk visible (else 409). The review
reads the document's chunks, which were masked at ingest, checks them against the public corpus
only, and returns findings that cite it. The output stays masked.

Audited as ``review`` with the document id, or as ``refused_injection`` when the ``focus`` is
refused as a prompt injection (400).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Security

from taxlens.agent.graph import review_document
from taxlens.agent.nodes.guards import INJECTION_REASON
from taxlens.agent.nodes.review import DocumentIncompleteError
from taxlens.agent.prompts import REVIEW_PROMPT_VERSION
from taxlens.api.deps import (
    CurrentUser,
    audit_event,
    get_current_user,
    get_repository,
    get_workspace,
)
from taxlens.api.errors import ApiError
from taxlens.api.middleware import current_request_id
from taxlens.api.ratelimit import limiter, per_minute
from taxlens.api.schemas import (
    CitationOut,
    ErrorResponse,
    FindingOut,
    ReviewRequest,
    ReviewResponse,
)
from taxlens.config import settings
from taxlens.llm.providers import model_name
from taxlens.observability.tracing import current_trace_id, request_span
from taxlens.security.audit import AuditRecord, request_hash
from taxlens.storage.base import Repository

INCOMPLETE = "The document was indexed moments ago and isn't fully searchable yet; try again"

router = APIRouter(tags=["review"])


@router.post(
    "/review",
    response_model=ReviewResponse,
    responses={
        400: {"model": ErrorResponse, "description": "The focus was refused"},
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `review` scope, or not a member"},
        404: {"model": ErrorResponse, "description": "No such document in this workspace"},
        409: {"model": ErrorResponse, "description": "The document is not indexed (yet)"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Over the rate limit; see `Retry-After`"},
        503: {"model": ErrorResponse, "description": "No LLM provider available"},
    },
)
@limiter.limit(lambda: per_minute(settings.rate_limit_review))
def review(
    request: Request,
    req: ReviewRequest,
    audit: Annotated[AuditRecord, Depends(audit_event("review"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["review"])],
    workspace_id: Annotated[str, Security(get_workspace, scopes=["review"])],
    repo: Annotated[Repository, Depends(get_repository)],
) -> ReviewResponse:
    audit.workspace_id = workspace_id
    audit.resource_id = req.document_id
    audit.prompt_version = REVIEW_PROMPT_VERSION
    audit.model = model_name()
    audit.route = "review"
    document = repo.get_document(workspace_id, req.document_id)
    if document is None:
        raise ApiError(404, "not_found", "No such document in this workspace")
    if document.status != "indexed":
        raise ApiError(409, "not_indexed", f"The document is {document.status}, not indexed")

    with request_span(
        "review", prompt_version=REVIEW_PROMPT_VERSION, request_id=current_request_id() or ""
    ):
        try:
            result = review_document(
                document.id,
                workspace_id=workspace_id,
                focus=req.focus,
                expected_chunks=document.chunk_count,
            )
        except DocumentIncompleteError:
            raise ApiError(409, "not_indexed", INCOMPLETE, {"Retry-After": "5"}) from None
        trace_id = current_trace_id()
    audit.trace_id = trace_id
    audit.pii_entity_counts = dict(result.get("pii_entity_counts") or {})
    if req.focus and (masked := result.get("masked_question")):
        audit.request_hash = request_hash(masked)
    if result.get("route") == "refuse":
        if result.get("route_reason") == INJECTION_REASON:
            audit.action = "refused_injection"
        raise ApiError(400, "refused", "The focus was refused as a possible prompt injection")
    return ReviewResponse(
        document_id=document.id,
        document_type=result.get("document_type") or "other",
        summary=result.get("summary") or "",
        findings=[FindingOut.model_validate(f) for f in result.get("findings") or []],
        citations=[CitationOut.model_validate(c) for c in result.get("citations") or []],
        trace_id=trace_id,
        prompt_version=REVIEW_PROMPT_VERSION,
        model=model_name(),
    )
