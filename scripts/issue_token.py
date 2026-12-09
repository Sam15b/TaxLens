"""Issue a long-lived token for a service account, such as CI's smoke test (``SMOKE_TOKEN``).

    uv run python -m scripts.create_user --email smoke@taxlens.invalid --service
    uv run python -m scripts.issue_token --email smoke@taxlens.invalid --scope ask --days 180

The token is printed alone on stdout, so it can go straight into a secret without being shown::

    uv run python -m scripts.issue_token --email smoke@taxlens.invalid --scope ask \\
        | gh secret set SMOKE_TOKEN --env production

It carries only the ``--scope`` scopes given (each one the user must hold) and the workspaces the
user is a member of now. It is signed with ``JWT_SECRET``, so run it with the deployment's secret
and repository: the steps are in docs/runbook.md § 3.2. Every request still re-checks the user, so
deactivating the account revokes the token before it expires; issue a new one to rotate it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import get_args

from taxlens.config import settings
from taxlens.security.auth import create_access_token
from taxlens.storage.base import Repository
from taxlens.storage.models import Scope

MAX_DAYS = 400
ALL_SCOPES: tuple[str, ...] = get_args(Scope)


class TokenError(Exception):
    """A problem to report to the operator (no traceback)."""


def issue(repo: Repository, *, email: str, scopes: Sequence[str], days: int) -> str:
    if not 1 <= days <= MAX_DAYS:
        raise TokenError(f"--days must be between 1 and {MAX_DAYS}")
    if len(settings.jwt_secret.get_secret_value().encode()) < 32:  # e.g. the "change-me" default
        raise TokenError("JWT_SECRET is not the deployment's secret: see docs/runbook.md § 3.2")
    user = repo.get_user_by_email(email.strip().lower())
    if user is None:
        raise TokenError(f"no user {email!r}: create it with scripts/create_user.py --service")
    if not user.is_active:
        raise TokenError(f"{user.email} is deactivated")
    missing = sorted(set(scopes) - set(user.scopes))
    if missing:
        raise TokenError(f"{user.email} does not hold the scope(s): {' '.join(missing)}")
    workspaces = [m.workspace_id for m in repo.memberships_for(user.id)]
    return create_access_token(user.id, scopes, workspaces, expires_minutes=days * 24 * 60)


def main(argv: list[str] | None = None, *, repo: Repository | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--email", required=True)
    p.add_argument(
        "--scope",
        action="append",
        required=True,
        choices=ALL_SCOPES,
        help="repeatable; give only what the caller needs",
    )
    p.add_argument("--days", type=int, default=180, help=f"lifetime, at most {MAX_DAYS}")
    a = p.parse_args(argv)

    if repo is None:
        from taxlens.storage.factory import get_repository

        repo = get_repository()
    try:
        token = issue(repo, email=a.email, scopes=a.scope, days=a.days)
    except TokenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(token)
    scopes = " ".join(sorted(set(a.scope)))
    print(f"issued a {a.days}-day token with scope(s) {scopes}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
