"""The Oracle schema bootstrap on a real database (``-m oracle``; docs/09-extensions.md § 9.1).

    docker compose --profile oracle up -d oracle
    uv run pytest -m oracle tests/integration/test_oracle_schema.py -q

The contract suite (test_vector_store_contract.py) covers what the store does; this covers what
``ensure_schema`` builds: the indexes are of the right kinds and a second run changes nothing.
"""

import array
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from tests.conftest import drop_oracle_table, oracle_test_pool

pytestmark = pytest.mark.oracle

DIM = 4


@pytest.fixture
def pool_and_table() -> Iterator[tuple[Any, str]]:
    pool = oracle_test_pool()
    table = f"test_{uuid.uuid4().hex[:12]}"
    yield pool, table
    try:
        drop_oracle_table(pool, table)
    finally:
        pool.close()


def test_ensure_schema_creates_everything_once(pool_and_table: tuple[Any, str]) -> None:
    from taxlens.retrieval.oracle_store import ensure_schema

    pool, table = pool_and_table
    up = table.upper()
    with pool.acquire() as conn:
        assert ensure_schema(conn, table, DIM) == [up, f"{up}_WS", f"{up}_VEC", f"{up}_TXT"]
        assert ensure_schema(conn, table, DIM) == []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT index_name, index_type, ityp_owner, ityp_name FROM user_indexes "
                "WHERE table_name = :t",
                t=up,
            )
            kinds = {name: rest for name, *rest in cur.fetchall()}
    assert kinds[f"{up}_VEC"][0] == "VECTOR"
    assert kinds[f"{up}_TXT"] == ["DOMAIN", "CTXSYS", "CONTEXT"]
    assert kinds[f"{up}_WS"][0] == "NORMAL" and kinds[f"{up}_PK"][0] == "NORMAL"


def test_vector_distance_ranks_by_cosine(pool_and_table: tuple[Any, str]) -> None:
    """The query the demo screenshot shows, on hand-made 4-d vectors."""
    from taxlens.retrieval.oracle_store import ensure_schema

    pool, table = pool_and_table
    rows = [
        ("a", [1.0, 0.0, 0.0, 0.0]),
        ("b", [0.7, 0.7, 0.0, 0.0]),
        ("c", [0.0, 0.0, 1.0, 0.0]),
    ]
    with pool.acquire() as conn:
        ensure_schema(conn, table, DIM)
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {table} (id, chunk_id, workspace_id, document_id, content, "  # noqa: S608
                "embedding, doc_type) VALUES (:n, :n, 'ws', 'doc', :n, :v, 'act')",
                [{"n": name, "v": array.array("f", vec)} for name, vec in rows],
            )
            conn.commit()
            cur.execute(
                f"SELECT chunk_id, ROUND(VECTOR_DISTANCE(embedding, :q, COSINE), 3) FROM {table} "  # noqa: S608
                "ORDER BY VECTOR_DISTANCE(embedding, :q, COSINE) FETCH APPROX FIRST 3 ROWS ONLY",
                q=array.array("f", [1.0, 0.1, 0.0, 0.0]),
            )
            ranked = cur.fetchall()
    assert [name for name, _ in ranked] == ["a", "b", "c"]
    assert ranked[0][1] < ranked[1][1] < ranked[2][1] == pytest.approx(1.0)
