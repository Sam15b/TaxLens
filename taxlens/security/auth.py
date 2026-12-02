"""Password hashing (argon2) and JWT encode/decode (docs/07-security-compliance.md § 7.4).

Tokens are HS256-signed with ``settings.jwt_secret`` and carry:

- ``sub``: the user id
- ``scopes``: the scopes granted at login (a subset of the user's scopes)
- ``ws``: the workspace ids the user was a member of at login
- ``iat`` / ``exp``: issued at / expiry
- ``jti``: a unique token id (for audit records and a future deny list)

The claims are a snapshot taken at login. The API dependencies re-check the user, their scopes and
their memberships in the repository on every request, so a change takes effect before ``exp``.
"""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from pwdlib import PasswordHash

from taxlens.config import settings

REQUIRED_CLAIMS = ("sub", "scopes", "ws", "iat", "exp", "jti")

_hasher = PasswordHash.recommended()  # argon2id
_DUMMY_HASH = _hasher.hash("taxlens-dummy-password")


class InvalidTokenError(Exception):
    """The token is expired, badly signed, malformed or missing a claim."""


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """True if ``password`` matches. A malformed hash is a mismatch, not an error."""
    try:
        return _hasher.verify(password, password_hash)
    except Exception:  # pwdlib raises for an unknown hash format
        return False


def burn_password_check() -> None:
    """Spend the time of one hash check, so an unknown email takes as long as a wrong password."""
    _hasher.verify("not-the-password", _DUMMY_HASH)


def create_access_token(
    user_id: str,
    scopes: Sequence[str],
    workspaces: Sequence[str],
    *,
    expires_minutes: int | None = None,
    now: datetime | None = None,
) -> str:
    issued = now or datetime.now(UTC)
    minutes = settings.jwt_expire_minutes if expires_minutes is None else expires_minutes
    claims: dict[str, Any] = {
        "sub": user_id,
        "scopes": sorted(set(scopes)),
        "ws": list(dict.fromkeys(workspaces)),
        "iat": issued,
        "exp": issued + timedelta(minutes=minutes),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(
        claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def decode_token(token: str) -> dict[str, Any]:
    """Verify the signature, expiry and required claims; raise InvalidTokenError otherwise."""
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],  # never trust the token's own "alg" header
            options={"require": list(REQUIRED_CLAIMS)},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(str(exc)) from exc
    if not (
        isinstance(claims["scopes"], list)
        and isinstance(claims["ws"], list)
        and all(isinstance(v, str) for v in [*claims["scopes"], *claims["ws"]])
    ):
        raise InvalidTokenError("scopes and ws must be lists of strings")
    return claims
