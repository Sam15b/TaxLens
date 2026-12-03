"""``GET /admin/audit``: read one workspace's audit log, newest first (docs/07 § 7.6).

Needs the ``admin`` scope, and no membership: an administrator reviews every tenant, so this is
the one deliberate cross-tenant read, one partition per call. ``workspace_id=_system`` lists
logins, failed logins and redactions. Reading the log is itself audited as ``read_audit``, filed
under the workspace that was read (or ``_system`` when that workspace doesn't exist).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Security

from taxlens.api.deps import CurrentUser, audit_event, get_current_user, get_repository
from taxlens.api.schemas import AuditEventOut, AuditListResponse, ErrorResponse
from taxlens.security.audit import SYSTEM_WORKSPACE_ID, AuditRecord
from taxlens.storage.base import Repository

router = APIRouter(tags=["admin"])

MAX_AUDIT_LIMIT = 500


@router.get(
    "/admin/audit",
    response_model=AuditListResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `admin` scope"},
        422: {"model": ErrorResponse, "description": "Validation error"},
    },
)
def list_audit(
    audit: Annotated[AuditRecord, Depends(audit_event("read_audit"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["admin"])],
    repo: Annotated[Repository, Depends(get_repository)],
    workspace_id: Annotated[str, Query(min_length=1, max_length=64)],
    limit: Annotated[int, Query(ge=1, le=MAX_AUDIT_LIMIT)] = 100,
) -> AuditListResponse:
    if workspace_id == SYSTEM_WORKSPACE_ID or repo.get_workspace(workspace_id) is not None:
        audit.workspace_id = workspace_id  # else the row goes to _system: no made-up partitions
    events = repo.list_audit(workspace_id, limit)
    return AuditListResponse(
        workspace_id=workspace_id,
        events=[AuditEventOut.model_validate(e.model_dump()) for e in events],
    )
