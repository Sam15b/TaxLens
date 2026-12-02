"""FastAPI dependencies: the repository, the caller and their workspace (docs/07 § 7.3, § 7.4).

Usage in a route::

    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])]
    workspace_id: Annotated[str, Security(get_workspace, scopes=["ask"])]

Giving both the same scopes lets FastAPI run ``get_current_user`` once per request.

A JWT is a snapshot taken at login, so every request also checks the repository: a deleted or
deactivated user gets 401, a scope taken away gets 403, and so does a removed membership, even
while the token is still unexpired.
"""

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Security
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

from taxlens.api.errors import ApiError
from taxlens.security.auth import InvalidTokenError, decode_token
from taxlens.storage.base import Repository
from taxlens.storage.factory import get_repository as _configured_repository

SCOPES = {
    "ask": "Ask questions",
    "review": "Review documents",
    "ingest": "Upload documents",
    "redact": "Redact text",
    "admin": "Administer users and see unmasked output",
}

# auto_error=False: a missing token gets our own 401 envelope rather than FastAPI's.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", scopes=SCOPES, auto_error=False)

NOT_A_MEMBER = "Not a member of this workspace"


def get_repository() -> Repository:
    """The configured repository. Tests swap it with ``app.dependency_overrides``."""
    return _configured_repository()


@dataclass(frozen=True)
class CurrentUser:
    id: str
    email: str
    scopes: frozenset[str]
    """Scopes in the token that the user still has."""
    workspace_ids: tuple[str, ...]
    """The token's ``ws`` claim. Use ``get_workspace``, which also checks the repository."""
    token_id: str


def get_current_user(
    security_scopes: SecurityScopes,
    token: Annotated[str | None, Depends(oauth2_scheme)],
    repo: Annotated[Repository, Depends(get_repository)],
) -> CurrentUser:
    challenge = "Bearer"
    if security_scopes.scopes:
        challenge += f' scope="{security_scopes.scope_str}"'
    headers = {"WWW-Authenticate": challenge}

    if not token:
        raise ApiError(401, "unauthorized", "Not authenticated", headers)
    try:
        claims = decode_token(token)
    except InvalidTokenError:
        raise ApiError(401, "invalid_token", "Invalid or expired token", headers) from None
    user = repo.get_user(claims["sub"])
    if user is None or not user.is_active:
        raise ApiError(401, "invalid_token", "Invalid or expired token", headers)

    scopes = frozenset(claims["scopes"]) & frozenset(user.scopes)
    missing = sorted(set(security_scopes.scopes) - scopes)
    if missing:
        raise ApiError(403, "insufficient_scope", f"Missing scope(s): {', '.join(missing)}")
    return CurrentUser(
        id=user.id,
        email=user.email,
        scopes=scopes,
        workspace_ids=tuple(claims["ws"]),
        token_id=claims["jti"],
    )


def _require_member(workspace_id: str, user: CurrentUser, repo: Repository) -> str:
    in_token = workspace_id in user.workspace_ids
    if not (
        in_token and any(m.workspace_id == workspace_id for m in repo.memberships_for(user.id))
    ):
        raise ApiError(403, "forbidden", NOT_A_MEMBER)
    return workspace_id


def get_workspace(
    x_workspace_id: Annotated[str, Header(min_length=1, max_length=64)],
    user: Annotated[CurrentUser, Security(get_current_user)],
    repo: Annotated[Repository, Depends(get_repository)],
) -> str:
    """The ``X-Workspace-Id`` the caller is a member of, by token claim **and** repository."""
    return _require_member(x_workspace_id, user, repo)


def get_optional_workspace(
    user: Annotated[CurrentUser, Security(get_current_user)],
    repo: Annotated[Repository, Depends(get_repository)],
    x_workspace_id: Annotated[str | None, Header(min_length=1, max_length=64)] = None,
) -> str | None:
    """Like ``get_workspace``, for routes where the header may be left out."""
    return None if x_workspace_id is None else _require_member(x_workspace_id, user, repo)
