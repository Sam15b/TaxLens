"""``POST /redact``: PII masking without any LLM call (docs/05-api-reference.md § 5.6).

The request text is never logged, stored or traced, and the response holds types and positions
only, never an original value.
"""

from typing import Annotated

from fastapi import APIRouter, Security

from taxlens.api.deps import CurrentUser, get_current_user
from taxlens.api.schemas import EntityOut, ErrorResponse, RedactRequest, RedactResponse
from taxlens.security.pii import get_masker

router = APIRouter(tags=["redact"])


# TODO(day 16): audit event with a hash of the text.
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
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["redact"])],
) -> RedactResponse:
    result = get_masker().mask(req.text, mode=req.mode)
    return RedactResponse(
        redacted_text=result.text,
        entities=[
            EntityOut(type=e.type, start=e.start, end=e.end, score=e.score) for e in result.entities
        ],
    )
