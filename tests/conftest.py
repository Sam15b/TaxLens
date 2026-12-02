"""Shared fixtures.

``repo`` is parametrised over Repository backends so the same contract tests run on each one.
SQLite runs everywhere; the Cosmos DB backend joins the list once it exists.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Tests run untraced, even with a PHOENIX_COLLECTOR_ENDPOINT in .env (set before settings load).
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = ""
# A 32+ byte signing key, so PyJWT doesn't warn and no developer secret is used.
os.environ["JWT_SECRET"] = "test-only-jwt-secret-0123456789abcdef"

from taxlens.storage.base import Repository  # noqa: E402
from taxlens.storage.sqlite_repo import SqliteRepository  # noqa: E402
from tests.fakes import FakeVectorStore  # noqa: E402

REPOSITORY_BACKENDS = ["sqlite"]


@pytest.fixture(params=REPOSITORY_BACKENDS)
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Repository]:
    if request.param == "sqlite":
        sqlite_repo = SqliteRepository(tmp_path / "taxlens.db", migrate=True)
        yield sqlite_repo
        sqlite_repo.dispose()
    else:  # pragma: no cover - future backends
        pytest.skip(f"backend {request.param} not available")


@pytest.fixture
def vector_store() -> FakeVectorStore:
    return FakeVectorStore()
