"""Delete the Pinecone namespaces that start with a prefix: the leftovers of CI and test runs.

    uv run python -m scripts.cleanup_pinecone --prefix ci-1234567-          # one CI run
    uv run python -m scripts.cleanup_pinecone --prefix test- --dry-run      # list test leftovers
    uv run python -m scripts.cleanup_pinecone --prefix ci- --index taxlens-ci --dry-run

The namespaces come from ``describe_index_stats()``; each match is emptied with
``delete(delete_all=True)``, after which Pinecone drops the namespace. ``--dry-run`` only lists
them. A prefix that could match the real corpus (``public``) or a client workspace (``ws-...``)
is refused, and so is an empty one, which would match everything. Free tier: the Starter plan
allows 100 namespaces per index, so a CI run that died before its cleanup must not leave its
namespaces behind for long. See docs/08-deployment-cicd.md § 8.4.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from taxlens.config import settings
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

# The namespaces of an unprefixed index (taxlens.retrieval.pinecone_store.namespace_for).
PROTECTED = (PUBLIC_WORKSPACE_ID, "ws-")


class CleanupError(Exception):
    """A problem to report to the operator (no traceback)."""


def check_prefix(prefix: str) -> str:
    if not prefix.strip():
        raise CleanupError("--prefix must not be empty: it would match every namespace")
    if prefix != prefix.strip():
        raise CleanupError(f"--prefix {prefix!r} has leading or trailing whitespace")
    for name in PROTECTED:
        if name.startswith(prefix) or prefix.startswith(name):
            raise CleanupError(
                f"--prefix {prefix!r} could match the {name!r} namespaces of a real index; "
                "use a run prefix such as ci-<run_id>- or test-"
            )
    return prefix


def matching_namespaces(index: Any, prefix: str) -> dict[str, int]:
    """``{namespace: vector count}`` for every namespace that starts with ``prefix``."""
    stats = index.describe_index_stats()
    return {
        name: int(getattr(summary, "vector_count", 0) or 0)
        for name, summary in sorted((stats.namespaces or {}).items())
        if name.startswith(prefix)
    }


def cleanup(index: Any, prefix: str, *, dry_run: bool = False) -> tuple[list[str], list[str]]:
    """Delete (or with ``dry_run`` only list) the matching namespaces.

    Returns ``(deleted, failed)``; one failed delete doesn't stop the others.
    """
    found = matching_namespaces(index, check_prefix(prefix))
    deleted: list[str] = []
    failed: list[str] = []
    for name, count in found.items():
        if dry_run:
            print(f"would delete {name} ({count} vectors)")
            continue
        try:
            index.delete(delete_all=True, namespace=name)
        except Exception as exc:  # e.g. already gone: a parallel cleanup got there first
            print(f"failed     {name}: {exc}", file=sys.stderr)
            failed.append(name)
        else:
            print(f"deleted    {name} ({count} vectors)")
            deleted.append(name)
    if not found:
        print(f"no namespaces start with {prefix!r}")
    return deleted, failed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prefix", required=True, help="namespace prefix, e.g. ci-<run_id>-")
    p.add_argument("--index", default=settings.pinecone_index)
    p.add_argument("--dry-run", action="store_true", help="list the namespaces, delete nothing")
    a = p.parse_args(argv)

    try:
        check_prefix(a.prefix)
    except CleanupError as exc:
        print(exc, file=sys.stderr)
        return 2
    if settings.pinecone_api_key is None:
        print("PINECONE_API_KEY is not set (add it to .env)", file=sys.stderr)
        return 2
    from pinecone import Pinecone

    index = Pinecone(api_key=settings.pinecone_api_key.get_secret_value()).Index(a.index)
    _, failed = cleanup(index, a.prefix, dry_run=a.dry_run)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
