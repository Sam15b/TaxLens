"""The Oracle store without a database: query building, the schema file, fusion and errors.

A fake pool records every statement and answers the ones a test cares about. What only a real
database can show (the SQL parses, the indexes work, ranking) is the contract suite's job, on
Oracle Database Free in CI's ``oracle`` job (tests/integration/test_vector_store_contract.py).
"""

import re
from collections.abc import Callable
from typing import Any

import pytest

oracledb = pytest.importorskip("oracledb", reason="uv sync --extra extensions")

from taxlens.retrieval import oracle_store as os_  # noqa: E402

# ── a fake pool ────────────────────────────────────────────────────────────────

Answer = Callable[[str, dict[str, Any]], list[tuple[Any, ...]]]


class FakeCursor:
    def __init__(self, db: "FakeDb") -> None:
        self.db = db
        self.rows: list[tuple[Any, ...]] = []
        self.description: list[tuple[str]] = []
        self.rowcount = 0
        self.arraysize = 100
        self.outputtypehandler: Any = None
        self.input_sizes: dict[str, Any] = {}

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def execute(self, sql: str, params: dict[str, Any] | None = None, **kw: Any) -> None:
        binds = {**(params or {}), **kw}
        self.db.executed.append((sql, binds))
        if self.db.fail is not None:
            raise self.db.fail
        names, self.rows = self.db.answer(sql, binds)
        self.description = [(n,) for n in names]
        self.rowcount = len(self.rows)

    def executemany(self, sql: str, rows: list[dict[str, Any]]) -> None:
        self.db.batches.append((sql, rows, dict(self.input_sizes)))

    def setinputsizes(self, **sizes: Any) -> None:
        self.input_sizes = sizes

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows

    def fetchone(self) -> tuple[Any, ...]:
        return self.rows[0]


class FakeConn:
    def __init__(self, db: "FakeDb") -> None:
        self.db = db

    def __enter__(self) -> "FakeConn":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.db)

    def commit(self) -> None:
        self.db.commits += 1


class FakeDb:
    """``answers``: (regex on the SQL, column names, rows or a function of the binds)."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.batches: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
        self.commits = 0
        self.fail: Exception | None = None
        self.answers: list[tuple[str, list[str], Any]] = []

    def on(self, pattern: str, names: list[str], rows: Any) -> None:
        self.answers.append((pattern, names, rows))

    def answer(self, sql: str, binds: dict[str, Any]) -> tuple[list[str], list[tuple[Any, ...]]]:
        for pattern, names, rows in self.answers:
            if re.search(pattern, sql, re.DOTALL):
                return names, rows(binds) if callable(rows) else rows
        return [], []

    def acquire(self) -> FakeConn:
        return FakeConn(self)

    def statements(self, pattern: str) -> list[tuple[str, dict[str, Any]]]:
        return [(s, b) for s, b in self.executed if re.search(pattern, s, re.DOTALL)]


@pytest.fixture
def db() -> FakeDb:
    return FakeDb()


# ── schema ─────────────────────────────────────────────────────────────────────


def test_schema_file_has_the_table_and_three_indexes() -> None:
    objects = os_.schema_objects("chunks", 384)
    assert [(o.kind, o.name) for o in objects] == [
        ("TABLE", "CHUNKS"),
        ("INDEX", "CHUNKS_WS"),
        ("INDEX", "CHUNKS_VEC"),
        ("INDEX", "CHUNKS_TXT"),
    ]
    table, _, vec, txt = (o.sql for o in objects)
    assert "VECTOR(384, FLOAT32)" in table and "{" not in table
    assert "PRIMARY KEY (id)" in table
    assert "NEIGHBOR PARTITIONS" in vec and "DISTANCE COSINE" in vec
    assert "CTXSYS.CONTEXT" in txt and "SYNC (ON COMMIT)" in txt


def test_ensure_schema_creates_only_what_is_missing(db: FakeDb) -> None:
    db.on("FROM user_objects", ["object_name"], [("CHUNKS",), ("CHUNKS_WS",)])
    created = os_.ensure_schema(db.acquire(), "chunks", 4)
    assert created == ["CHUNKS_VEC", "CHUNKS_TXT"]
    assert [s.split()[1] for s, _ in db.statements("^CREATE")] == ["VECTOR", "INDEX"]


def test_ensure_schema_does_nothing_the_second_time(db: FakeDb) -> None:
    names = [(o.name,) for o in os_.schema_objects("chunks", 4)]
    db.on("FROM user_objects", ["object_name"], names)
    assert os_.ensure_schema(db.acquire(), "chunks", 4) == []
    assert db.statements("^CREATE") == []


def ora_error(code: int) -> oracledb.DatabaseError:
    class Err:
        def __init__(self, code: int) -> None:
            self.code = code

    return oracledb.DatabaseError(Err(code))


def test_ensure_schema_tolerates_a_concurrent_creator() -> None:
    class Racing(FakeDb):
        def answer(self, sql: str, binds: dict[str, Any]) -> Any:
            if sql.startswith("CREATE TABLE"):
                raise ora_error(955)  # ORA-00955: name is already used by an existing object
            return super().answer(sql, binds)

    db = Racing()
    assert os_.ensure_schema(db.acquire(), "chunks", 4) == ["CHUNKS_WS", "CHUNKS_VEC", "CHUNKS_TXT"]


def test_ensure_schema_raises_other_errors() -> None:
    class NoText(FakeDb):
        def answer(self, sql: str, binds: dict[str, Any]) -> Any:
            if "CTXSYS" in sql:
                raise ora_error(29833)  # e.g. Oracle Text not installed (a -slim image)
            return super().answer(sql, binds)

    with pytest.raises(oracledb.DatabaseError):
        os_.ensure_schema(NoText().acquire(), "chunks", 4)
