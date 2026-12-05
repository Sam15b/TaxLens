"""Select the Repository implementation from settings (DB_BACKEND=sqlite|cosmos)."""

from functools import lru_cache

from taxlens.config import settings
from taxlens.storage.base import Repository


@lru_cache
def get_repository() -> Repository:
    if settings.db_backend == "sqlite":
        from taxlens.storage.sqlite_repo import SqliteRepository

        return SqliteRepository(settings.sqlite_path)
    # Containers must already exist: scripts/init_cosmos.py (emulator) or the deploy script.
    from taxlens.storage.cosmos_repo import CosmosRepository

    return CosmosRepository.from_settings()
