"""Bootstrap a user and their workspaces in the configured repository.

    uv run python scripts/create_user.py --email you@example.com --admin
    uv run python scripts/create_user.py --email analyst@example.com --workspace "Client A"
    uv run python scripts/create_user.py --email mcp@example.com --service --workspace "Client A"

Scopes: ``--admin`` gets every scope (and joins the ``public`` workspace as its owner, so it can
manage the public corpus); ``--service`` gets ``ask``, ``redact`` and ``review``, for the MCP
server; anyone else gets every scope except ``admin``.

The ``public`` workspace is created if it is missing. ``--workspace NAME`` (repeatable) creates the
workspace if needed and adds the user to it; a name always maps to the same workspace id, so running
the script again for another user joins the same workspace. The password is asked for with
``getpass``, never taken as an argument (it would end up in the shell history); scripts such as
``scripts/smoke.ps1`` pipe it in with ``--password-stdin`` instead. Running the script
for an existing email adds the workspaces only: it never changes a password or scopes.

Run ``uv run alembic upgrade head`` first. See docs/03-local-setup.md § 3.6.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from collections.abc import Callable, Sequence
from typing import TextIO
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.exc import OperationalError

from taxlens.security.auth import hash_password
from taxlens.storage.base import AlreadyExistsError, Repository
from taxlens.storage.models import (
    PUBLIC_WORKSPACE_ID,
    Membership,
    Role,
    Scope,
    User,
    Workspace,
)

ADMIN_SCOPES: list[Scope] = ["ask", "review", "ingest", "redact", "admin"]
SERVICE_SCOPES: list[Scope] = ["ask", "redact", "review"]
ANALYST_SCOPES: list[Scope] = ["ask", "review", "ingest", "redact"]
MIN_PASSWORD_LENGTH = 12

_WORKSPACE_NAMESPACE = uuid5(NAMESPACE_URL, "https://github.com/Sam15b/TaxLens/workspaces")


class BootstrapError(Exception):
    """A problem to report to the operator (no traceback)."""


def workspace_id_for(name: str) -> str:
    """The same name (ignoring case and outer spaces) always gives the same workspace id."""
    return str(uuid5(_WORKSPACE_NAMESPACE, name.strip().casefold()))


def ensure_workspace(repo: Repository, workspace: Workspace) -> bool:
    """Create the workspace if it is missing. True if it was created."""
    if repo.get_workspace(workspace.id) is not None:
        return False
    try:
        repo.create_workspace(workspace)
    except AlreadyExistsError:  # created concurrently
        return False
    return True


def ensure_member(repo: Repository, user_id: str, workspace_id: str, role: Role) -> bool:
    """Add the membership if it is missing. True if it was added."""
    try:
        repo.add_member(Membership(user_id=user_id, workspace_id=workspace_id, role=role))
    except AlreadyExistsError:
        return False
    return True


def check_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise BootstrapError(f"the password must be at least {MIN_PASSWORD_LENGTH} characters")
    return password


def read_password_stdin(stream: TextIO | None = None) -> str:
    """The first line of stdin, for scripts (``--password-stdin``): never an argument.

    A leading byte order mark is dropped: Windows PowerShell 5.1 adds one to piped text.
    """
    line = (stream or sys.stdin).readline().rstrip("\r\n")
    return check_password(line.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}"))


def prompt_password(ask: Callable[[str], str] = getpass.getpass) -> str:
    password = check_password(ask("Password: "))
    if ask("Repeat password: ") != password:
        raise BootstrapError("the passwords do not match")
    return password


def bootstrap(
    repo: Repository,
    *,
    email: str,
    scopes: Sequence[Scope],
    workspaces: Sequence[str] = (),
    admin: bool = False,
    ask_password: Callable[[], str] = prompt_password,
) -> list[str]:
    """Create the public workspace, the user and their memberships. Returns what was done.

    Everything is validated before the first write, so bad input leaves the repository untouched.
    """
    email = email.strip().lower()
    local, at, domain = email.partition("@")
    if not (local and at and "." in domain):
        raise BootstrapError(f"invalid email address: {email!r}")
    names = [name.strip() for name in workspaces]
    if not all(names):
        raise BootstrapError("a workspace name cannot be empty")
    if any(len(name) > 200 for name in names):
        raise BootstrapError("a workspace name can be at most 200 characters")

    user = repo.get_user_by_email(email)
    password_hash = hash_password(ask_password()) if user is None else None

    report: list[str] = []
    public = Workspace(id=PUBLIC_WORKSPACE_ID, name="Public corpus", is_public=True)
    if ensure_workspace(repo, public):
        report.append("created workspace 'public'")

    if user is None:
        assert password_hash is not None
        user = User(email=email, password_hash=password_hash, scopes=list(scopes))
        repo.create_user(user)
        report.append(f"created user {user.email} ({user.id}) with scopes {' '.join(scopes)}")
    else:
        report.append(f"user {user.email} exists: password and scopes left unchanged")
        if sorted(user.scopes) != sorted(scopes):
            report.append(f"  note: their scopes stay {' '.join(user.scopes) or '(none)'}")

    role: Role = "owner" if admin else "member"
    targets = [public] if admin else []
    for name in names:
        workspace = Workspace(id=workspace_id_for(name), name=name)
        if ensure_workspace(repo, workspace):
            report.append(f"created workspace {workspace.name!r} ({workspace.id})")
        targets.append(workspace)
    for workspace in targets:
        if ensure_member(repo, user.id, workspace.id, role):
            report.append(f"added {user.email} to {workspace.name!r} as {role}")
    return report


def main(
    argv: list[str] | None = None,
    *,
    repo: Repository | None = None,
    ask_password: Callable[[], str] = prompt_password,
) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--email", required=True)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--admin", action="store_true", help="every scope, owner of 'public'")
    kind.add_argument("--service", action="store_true", help="ask, redact, review (for MCP)")
    p.add_argument("--workspace", action="append", default=[], metavar="NAME", help="repeatable")
    p.add_argument(
        "--password-stdin", action="store_true", help="read the password from stdin (scripts)"
    )
    a = p.parse_args(argv)
    if a.password_stdin:
        ask_password = read_password_stdin

    scopes = ADMIN_SCOPES if a.admin else SERVICE_SCOPES if a.service else ANALYST_SCOPES
    if repo is None:
        from taxlens.storage.factory import get_repository

        repo = get_repository()
    try:
        report = bootstrap(
            repo,
            email=a.email,
            scopes=scopes,
            workspaces=a.workspace,
            admin=a.admin,
            ask_password=ask_password,
        )
    except BootstrapError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        print(
            "error: the database has no tables: run `uv run alembic upgrade head`", file=sys.stderr
        )
        return 1
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
