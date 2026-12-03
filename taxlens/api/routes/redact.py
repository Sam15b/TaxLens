"""``POST /redact``: PII masking without any LLM call (docs/05-api-reference.md § 5.6).

The request text is never logged, stored or traced, and the response holds types and positions
only, never an original value. The audit row keeps the sha256 of the redacted text and the count
of each entity type (filed under ``_system``: redaction is not tied to a workspace).
"""

from collections import Counter
from typing import Annotated

from fastapi import APIRouter, Depends, Security

from taxlens.api.deps import CurrentUser, audit_event, get_current_user
from taxlens.api.schemas import EntityOut, ErrorResponse, RedactRequest, RedactResponse
from taxlens.security.audit import AuditRecord, request_hash
from taxlens.security.pii import get_masker

router = APIRouter(tags=["redact"])


@router.post(
    "/redact",
    response_model=RedactResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `redact` scope"},
        422: {"model": ErrorResponse, "description": "Validation error"},
    },
)
def redact(
    req: RedactRequest,
    audit: Annotated[AuditRecord, Depends(audit_event("redact"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["redact"])],
) -> RedactResponse:
    result = get_masker().mask(req.text, mode=req.mode)
    audit.request_hash = request_hash(result.text)
    audit.pii_entity_counts = dict(Counter(e.type for e in result.entities))
    return RedactResponse(
        redacted_text=result.text,
        entities=[
            EntityOut(type=e.type, start=e.start, end=e.end, score=e.score) for e in result.entities
        ],
    )
