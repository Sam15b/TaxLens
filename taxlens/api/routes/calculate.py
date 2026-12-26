"""``POST /calculate``: income tax from the versioned slab rules, with no LLM involved
(docs/05-api-reference.md § 5.10).

The same calculator as ``/ask``'s calc route, for callers that already have the figures, such as
the MCP server. Needs the ``ask`` scope, since ``/ask`` gives the same numbers.

Audited as ``calculate`` under ``_system`` (it isn't tied to a workspace). The row has no
``request_hash``: a few round numbers could be guessed back from their hash.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Security

from taxlens.api.deps import CurrentUser, audit_event, get_current_user
from taxlens.api.errors import ApiError
from taxlens.api.schemas import CalculateRequest, CalculateResponse, ErrorResponse
from taxlens.security.audit import AuditRecord
from taxlens.tools.tax_calculator import UnsupportedTaxYearError, compute_tax, describe_basis

router = APIRouter(tags=["calculate"])


@router.post(
    "/calculate",
    response_model=CalculateResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `ask` scope"},
        422: {"model": ErrorResponse, "description": "Validation error, or no rules for the year"},
    },
)
def calculate(
    req: CalculateRequest,
    audit: Annotated[AuditRecord, Depends(audit_event("calculate"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])],
) -> CalculateResponse:
    audit.route = "calc"
    try:
        result = compute_tax(req)
    except UnsupportedTaxYearError as exc:
        raise ApiError(422, "unsupported_tax_year", str(exc)) from None
    return CalculateResponse.model_validate(
        {**result.model_dump(), "basis": describe_basis(result)}
    )
