"""Create the TaxLens database and containers on the local Cosmos DB emulator.

    docker compose --profile cosmos up -d cosmos
    uv run python -m scripts.init_cosmos                 # COSMOS_ENDPOINT/COSMOS_DATABASE from .env

Local emulator only. In Azure the deploy script creates the containers: with managed identity
the data-plane SDK the app uses can't create databases or containers. The containers and their
partition keys come from ``taxlens.storage.cosmos_repo.CONTAINERS``. Running it twice is safe.
"""

from __future__ import annotations

import argparse
import os
import sys

from azure.cosmos import CosmosClient, DatabaseProxy, PartitionKey

from taxlens.storage.cosmos_repo import CONTAINERS

EMULATOR_ENDPOINT = "http://localhost:8081/"
# The emulator's published, well-known key (it is in Microsoft's docs; not a secret).
EMULATOR_KEY = (
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw=="  # noqa: E501, S105  # gitleaks:allow
)


def create_containers(client: CosmosClient, database: str) -> DatabaseProxy:
    """Create the database and every container if they don't exist yet."""
    db = client.create_database_if_not_exists(id=database)
    for name, partition_key in CONTAINERS.items():
        db.create_container_if_not_exists(id=name, partition_key=PartitionKey(path=partition_key))
    return db


def main(argv: list[str] | None = None) -> int:
    from taxlens.config import settings

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--endpoint", default=settings.cosmos_endpoint or EMULATOR_ENDPOINT)
    p.add_argument("--database", default=settings.cosmos_database)
    a = p.parse_args(argv)

    host = a.endpoint.split("//", 1)[-1].split(":", 1)[0].split("/", 1)[0]
    if host not in {"localhost", "127.0.0.1", "cosmos"}:
        print("error: this script is for the local emulator only", file=sys.stderr)
        return 1
    key = settings.cosmos_key.get_secret_value() if settings.cosmos_key else None
    client = CosmosClient(a.endpoint, credential=key or os.environ.get("COSMOS_KEY", EMULATOR_KEY))
    create_containers(client, a.database)
    print(f"database {a.database!r} ready at {a.endpoint}: {', '.join(CONTAINERS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
