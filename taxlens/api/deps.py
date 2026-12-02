"""FastAPI dependencies shared by the routes (docs/07-security-compliance.md § 7.4)."""

from taxlens.storage.base import Repository
from taxlens.storage.factory import get_repository as _configured_repository


def get_repository() -> Repository:
    """The configured repository. Tests swap it with ``app.dependency_overrides``."""
    return _configured_repository()
