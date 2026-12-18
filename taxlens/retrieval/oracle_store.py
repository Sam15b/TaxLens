"""Extension backend: Oracle Database 23ai / 26ai Free, AI Vector Search + Oracle Text.

- **One table** (``ORACLE_TABLE``, default ``chunks``) holds every workspace, and every read
  filters on ``workspace_id``. The schema is in ``oracle_schema.sql``: a ``VECTOR(384, FLOAT32)``
  column with an IVF vector index, and an Oracle Text ``CONTEXT`` index synced on commit.
- **Row id** = ``uuid5(workspace_id/chunk_id)``, as in the Qdrant store: chunk ids are unique only
  within a workspace, so two tenants never share a row.
- **Hybrid search**: a semantic query (``VECTOR_DISTANCE`` with ``FETCH APPROX``) and a keyword
  query (``CONTAINS`` with each term escaped in braces and joined by ``ACCUM``) return ids only,
  ``fusion.rrf_fuse`` merges them in Python, and one more query loads the winners.
- ``python-oracledb`` in thin mode (no Oracle client install) with a connection pool. Vectors are
  bound as ``array.array("f")``, which the driver sends as a ``VECTOR``.

See docs/09-extensions.md § 9.1.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import oracledb

log = logging.getLogger(__name__)

SCHEMA_FILE = Path(__file__).with_name("oracle_schema.sql")
# A table name goes into SQL text (identifiers can't be bound), so it is checked first. Index
# names add up to 4 characters to it, and Oracle allows 128.
TABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,99}")


# ── schema ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SchemaObject:
    name: str  # upper case, as the data dictionary stores it
    kind: str  # "TABLE" or "INDEX"
    sql: str


_CREATES = re.compile(r"CREATE\s+(?:VECTOR\s+)?(TABLE|INDEX)\s+(\w+)", re.IGNORECASE)


def check_table_name(table: str) -> str:
    if not TABLE_NAME.fullmatch(table):
        raise ValueError(f"not a valid table name: {table!r}")
    return table


def schema_objects(table: str, dim: int) -> list[SchemaObject]:
    """The statements of ``oracle_schema.sql`` for this table and dimension, in order."""
    check_table_name(table)
    text = "\n".join(
        line
        for line in SCHEMA_FILE.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )
    objects = []
    for stmt in (s.strip() for s in text.split(";")):
        if not stmt:
            continue
        sql = stmt.replace("{table}", table).replace("{dim}", str(int(dim)))
        found = _CREATES.match(sql)
        if found is None:
            raise ValueError(f"oracle_schema.sql: not a CREATE TABLE/INDEX statement: {sql[:60]}")
        objects.append(SchemaObject(found[2].upper(), found[1].upper(), sql))
    return objects


def ensure_schema(conn: Any, table: str, dim: int) -> list[str]:
    """Create whatever of the schema is missing; returns the names of the objects created (none
    the second time). Safe to run while another process does the same."""
    with conn.cursor() as cur:
        cur.execute("SELECT object_name FROM user_objects WHERE object_type IN ('TABLE', 'INDEX')")
        existing = {name for (name,) in cur.fetchall()}
        created = []
        for obj in schema_objects(table, dim):
            if obj.name in existing:
                continue
            try:
                cur.execute(obj.sql)
            except oracledb.DatabaseError as exc:
                # ORA-00955: the name is taken (another process created it first).
                if getattr(exc.args[0], "code", None) != 955:
                    raise
            else:
                created.append(obj.name)
    return created
