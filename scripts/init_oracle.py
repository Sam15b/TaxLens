"""Create the Oracle backend's table and indexes (taxlens/retrieval/oracle_schema.sql).

    docker compose --profile oracle up -d oracle      # the first start takes a few minutes
    uv sync --extra extensions                        # python-oracledb (thin mode, no client)
    uv run python -m scripts.init_oracle              # ORACLE_DSN/USER/PASSWORD/TABLE from .env

Running it twice is safe: it creates only what is missing and says so. The store does the same on
first use, so this is for setting the database up ahead of time, or checking that it is.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    import oracledb

    from taxlens.config import settings
    from taxlens.retrieval.oracle_store import ensure_schema

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--dsn", default=settings.oracle_dsn)
    p.add_argument("--user", default=settings.oracle_user)
    p.add_argument("--table", default=settings.oracle_table)
    a = p.parse_args(argv)

    try:
        conn = oracledb.connect(
            user=a.user, password=settings.oracle_password.get_secret_value(), dsn=a.dsn
        )
    except oracledb.Error as exc:
        print(f"error: can't connect to {a.dsn} as {a.user}: {exc}", file=sys.stderr)
        return 1
    with conn:
        created = ensure_schema(conn, a.table, settings.embedding_dim)
    if created:
        print(f"created {', '.join(created)} in {a.user}@{a.dsn}")
    else:
        print(f"table {a.table.upper()} and its indexes already exist in {a.user}@{a.dsn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
