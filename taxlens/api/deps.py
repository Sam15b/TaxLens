"""FastAPI dependencies: the repository, the caller and their workspace (docs/07 § 7.3, § 7.4).

Usage in a route::

    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ask"])]
    workspace_id: Annotated[str, Security(get_workspace, scopes=["ask"])]

Giving both the same scopes lets FastAPI run ``get_current_user`` once per request.

Every route except the probes also takes an audit record as its **first** dependency, so the audit
row also records the 403s that the auth dependencies raise after it (docs/07 § 7.6)::

    audit: Annotated[AuditRecord, Depends(audit_event("ask"))]

A JWT is a snapshot taken at login, so every request also checks the repository: a deleted or
deactivated user gets 401, a scope taken away gets 403, and so does a removed membership, even
while the token is still unexpired.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Request, Security
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

from taxlens.api.errors import ApiError
from taxlens.retrieval.base import VectorStore
from taxlens.security.audit import AuditRecord, outcome_for, write_audit_event
from taxlens.security.auth import InvalidTokenError, decode_token
from taxlens.storage.base import Repository
from taxlens.storage.blob import BlobStore
from taxlens.storage.blob import get_blob_store as _configured_blob_store
from taxlens.storage.factory import get_repository as _configured_repository
from taxlens.storage.models import AuditAction
from taxlens.storage.queue import IngestQueue
from taxlens.storage.queue import get_ingest_queue as _configured_ingest_queue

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


def get_vector_store() -> VectorStore:
    """The configured vector store. Tests swap it with ``app.dependency_overrides``."""
    from taxlens.retrieval.factory import get_vector_store as configured

    return configured()


def get_blob_store() -> BlobStore:
    """The configured blob store. Tests swap it with ``app.dependency_overrides``."""
    return _configured_blob_store()


def get_ingest_queue() -> IngestQueue:
    """The configured ingest queue. Tests swap it with ``app.dependency_overrides``."""
    return _configured_ingest_queue()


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
    request: Request,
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
    request.state.user_id = user.id  # for the audit row, even if a scope check fails below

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


def audit_event(
    action: AuditAction, *, failure_action: AuditAction | None = None
) -> Callable[..., Iterator[AuditRecord]]:
    """A dependency that yields an ``AuditRecord`` for ``action`` and appends it to the audit log
    when the request is over: exactly one row per call, failed calls included.

    A request that fails is recorded with ``outcome`` ``refused`` (4xx), ``not_found`` (404) or
    ``error``, and as ``failure_action`` if given (``login`` → ``login_failed``); otherwise as the
    action the route last set (``review`` → ``refused_injection``). A 401 is not recorded: the
    caller never proved who they are, so there is no one to attribute it to. Nor is a 429: a flood
    must not turn into a flood of writes, and the calls that used the limit up are in the log.
    """

    def dependency(
        request: Request, repo: Annotated[Repository, Depends(get_repository)]
    ) -> Iterator[AuditRecord]:
        record = AuditRecord(action=action)

        def write() -> None:
            write_audit_event(
                repo,
                record,
                claimed_workspace=request.headers.get("x-workspace-id"),
                user_id=getattr(request.state, "user_id", None),
                request_id=getattr(request.state, "request_id", None),
            )

        try:
            yield record
        except Exception as exc:
            if getattr(exc, "status_code", None) not in (401, 429):
                record.outcome = outcome_for(exc)
                record.action = failure_action or record.action
                write()
            raise
        write()

    dependency.__name__ = f"audit_{action}"
    return dependency
