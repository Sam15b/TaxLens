"""``POST /auth/token``: OAuth2 password flow that returns a JWT (docs/05-api-reference.md § 5.2).

Form-encoded, so the Swagger "Authorize" button works. A wrong email, a wrong password and an
inactive account all get the same 400 ``invalid_grant`` response, and an unknown email still pays
for one hash check, so neither the body nor the timing tells which accounts exist.
"""

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.security import OAuth2PasswordRequestForm

from taxlens.api.deps import get_repository
from taxlens.api.errors import ApiError
from taxlens.api.schemas import ErrorResponse, TokenResponse
from taxlens.config import settings
from taxlens.security.auth import burn_password_check, create_access_token, verify_password
from taxlens.storage.base import Repository

router = APIRouter(tags=["auth"])

INVALID_GRANT = "Incorrect email or password"


# TODO(day 16): audit "login" / "login_failed" events.
@router.post(
    "/auth/token",
    response_model=TokenResponse,
    responses={400: {"model": ErrorResponse, "description": "Wrong credentials"}},
)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    repo: Annotated[Repository, Depends(get_repository)],
) -> TokenResponse:
    user = repo.get_user_by_email(form.username)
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
