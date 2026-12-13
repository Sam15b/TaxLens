"""``POST /auth/token``: OAuth2 password flow that returns a JWT (docs/05-api-reference.md § 5.2).

Form-encoded, so the Swagger "Authorize" button works. A wrong email, a wrong password and an
inactive account all get the same 400 ``invalid_grant`` response, and an unknown email still pays
for one hash check, so neither the body nor the timing tells which accounts exist.

Every attempt is audited under ``_system``: ``login`` with the user id, or ``login_failed`` (with
the user id when the email belongs to an account, so repeated failures on one account show up).

Limited to ``RATE_LIMIT_LOGIN`` attempts a minute per client address, right or wrong, checked
before the argon2 hash: guessing is slow, and a flood doesn't cost CPU.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import OAuth2PasswordRequestForm

from taxlens.api.deps import audit_event, get_repository
from taxlens.api.errors import ApiError
from taxlens.api.ratelimit import limiter, per_minute
from taxlens.api.schemas import ErrorResponse, TokenResponse
from taxlens.config import settings
from taxlens.security.audit import AuditRecord
from taxlens.security.auth import burn_password_check, create_access_token, verify_password
from taxlens.storage.base import Repository

router = APIRouter(tags=["auth"])

INVALID_GRANT = "Incorrect email or password"


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Wrong credentials"},
        429: {"model": ErrorResponse, "description": "Over the rate limit; see `Retry-After`"},
    },
)
@limiter.limit(lambda: per_minute(settings.rate_limit_login))
def login(
    request: Request,
    audit: Annotated[AuditRecord, Depends(audit_event("login", failure_action="login_failed"))],
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    repo: Annotated[Repository, Depends(get_repository)],
) -> TokenResponse:
    user = repo.get_user_by_email(form.username)
    if user is not None:
        audit.user_id = user.id
    if user is None:
        burn_password_check()
        raise ApiError(400, "invalid_grant", INVALID_GRANT)
    if not verify_password(form.password, user.password_hash) or not user.is_active:
        raise ApiError(400, "invalid_grant", INVALID_GRANT)

    # Grant what was asked for, but never more than the user has; nothing asked = everything.
    requested = set(form.scopes)
    granted = [s for s in user.scopes if not requested or s in requested]
    workspaces = [m.workspace_id for m in repo.memberships_for(user.id)]
    token = create_access_token(user.id, granted, workspaces)
    return TokenResponse(
        access_token=token,
        expires_in=settings.jwt_expire_minutes * 60,
        scope=" ".join(sorted(granted)),
    )
