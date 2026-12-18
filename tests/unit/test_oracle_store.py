"""The Oracle store without a database: query building, the schema file, fusion and errors.

A fake pool records every statement and answers the ones a test cares about. What only a real
database can show (the SQL parses, the indexes work, ranking) is the contract suite's job, on
Oracle Database Free in CI's ``oracle`` job (tests/integration/test_vector_store_contract.py).
"""

import array
import re
from collections.abc import Callable, Iterator
from datetime import date, datetime
from typing import Any

import pytest

oracledb = pytest.importorskip("oracledb", reason="uv sync --extra extensions")

from taxlens.config import settings  # noqa: E402
from taxlens.retrieval import oracle_store as os_  # noqa: E402
from taxlens.retrieval.base import (  # noqa: E402
    ChunkRecord,
    VectorStoreUnavailableError,
    chunk_id,
)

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


@pytest.fixture
def store(db: FakeDb) -> os_.OracleStore:
    return os_.OracleStore(db, table="chunks", dim=4)


def record(ws: str, doc: str, n: int, text: str, **fields: Any) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id(doc, n),
        workspace_id=ws,
        document_id=doc,
        content=text,
        embedding=[1.0, 0.0, 0.0, float(n)],
        doc_type=fields.pop("doc_type", "act"),
        **fields,
    )


def row(ws: str, doc: str, n: int, text: str = "t", **fields: Any) -> tuple[Any, ...]:
    """A row as the store's SELECT returns it (``HIT_COLUMNS`` order)."""
    cid = chunk_id(doc, n)
    values = {
        "id": os_.row_id(ws, cid),
        "chunk_id": cid,
        "content": text,
        "workspace_id": ws,
        "document_id": doc,
        "doc_type": "act",
        "suspicious": False,
        **fields,
    }
    return tuple(values.get(c) for c in os_.HIT_COLUMNS)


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


def test_schema_columns_match_what_the_store_writes() -> None:
    table = os_.schema_objects("chunks", 384)[0].sql
    declared = re.findall(r"^\s+(\w+)\s+(?:VARCHAR2|CLOB|VECTOR|DATE|NUMBER|BOOLEAN)", table, re.M)
    assert tuple(declared) == os_.COLUMNS


@pytest.mark.parametrize("bad", ["", "1chunks", "chunks; DROP TABLE x", "a-b", "x" * 101])
def test_table_names_are_checked_before_they_reach_sql(bad: str) -> None:
    with pytest.raises(ValueError, match="table name"):
        os_.schema_objects(bad, 384)
    with pytest.raises(ValueError, match="table name"):
        os_.OracleStore(FakeDb(), table=bad)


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


# ── writes ─────────────────────────────────────────────────────────────────────


def test_upsert_merges_in_batches_with_typed_binds(db: FakeDb, store: os_.OracleStore) -> None:
    chunks = [record("ws", "doc", n, f"chunk {n}") for n in range(os_.UPSERT_BATCH + 5)]
    chunks[0] = record(
        "ws", "doc", 0, "first", section="80C", issued_on=date(2024, 4, 1), page=3, suspicious=True
    )
    store.upsert(chunks)
    assert [len(rows) for _, rows, _ in db.batches] == [os_.UPSERT_BATCH, 5]
    assert db.commits == 1  # one transaction: all or nothing, and one Oracle Text sync
    sql, rows, sizes = db.batches[0]
    assert sql.startswith("MERGE INTO chunks t USING (SELECT :id AS id")
    assert "ON (t.id = s.id)" in sql and "t.workspace_id =" not in sql  # the key never changes
    first = rows[0]
    assert first["id"] == os_.row_id("ws", chunk_id("doc", 0)) and first["chunk_id"] == "doc#00000"
    assert first["embedding"] == array.array("f", [1.0, 0.0, 0.0, 0.0])
    assert (first["section"], first["issued_on"], first["page"]) == ("80C", date(2024, 4, 1), 3)
    assert first["suspicious"] is True and rows[1]["section"] is None
    assert set(first) == set(os_.COLUMNS)
    assert sizes["embedding"] is oracledb.DB_TYPE_VECTOR
    assert sizes["content"] is oracledb.DB_TYPE_CLOB


def test_upsert_of_nothing_touches_nothing(db: FakeDb, store: os_.OracleStore) -> None:
    store.upsert([])
    assert db.batches == [] and db.commits == 0


def test_row_id_depends_on_the_workspace() -> None:
    assert os_.row_id("a", "doc#00000") != os_.row_id("b", "doc#00000")
    assert os_.row_id("a", "doc#00000") == os_.row_id("a", "doc#00000")


# ── reads ──────────────────────────────────────────────────────────────────────


def test_document_chunks_are_sorted_with_pinecone_style_metadata(
    db: FakeDb, store: os_.OracleStore
) -> None:
    db.on(
        "document_id = :d",
        list(os_.HIT_COLUMNS),
        [
            row("ws", "doc", 1, "second", page=2),
            row(
                "ws",
                "doc",
                0,
                "first",
                section="80C",
                issued_on=datetime(2024, 4, 1),
                page=1,
                suspicious=True,
            ),
        ],
    )
    found = store.document_chunks(document_id="doc", workspace_id="ws")
    assert [h.chunk_id for h in found] == ["doc#00000", "doc#00001"]
    assert {h.score for h in found} == {0.0} and {h.document_id for h in found} == {"doc"}
    meta = found[0].metadata
    assert meta == {
        "workspace_id": "ws",
        "document_id": "doc",
        "doc_type": "act",
        "section": "80C",
        "issued_on": "2024-04-01",
        "page": 1,
        "suspicious": True,
    }
    assert "act" not in found[1].metadata  # no nulls, as in Pinecone


def test_counts(db: FakeDb, store: os_.OracleStore) -> None:
    db.on("COUNT", ["n"], [(7,)])
    assert store.document_count(document_id="doc", workspace_id="ws") == 7
    assert store.count("ws") == 7


def test_clobs_are_fetched_as_text() -> None:
    class Meta:
        type_code = oracledb.DB_TYPE_CLOB

    class Cursor:
        arraysize = 50

        def var(self, kind: Any, arraysize: int) -> tuple[Any, int]:
            return kind, arraysize

    assert os_._lobs_as_text(Cursor(), Meta()) == (oracledb.DB_TYPE_LONG, 50)
    Meta.type_code = oracledb.DB_TYPE_VARCHAR
    assert os_._lobs_as_text(Cursor(), Meta()) is None


# ── errors ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.upsert([record("ws", "d", 0, "t")]),
        lambda s: s.document_chunks(document_id="d", workspace_id="ws"),
        lambda s: s.document_count(document_id="d", workspace_id="ws"),
        lambda s: s.count("ws"),
    ],
)
def test_a_failing_database_becomes_vector_store_unavailable(call: Any) -> None:
    class Down(FakeDb):
        def acquire(self) -> FakeConn:
            raise oracledb.OperationalError("DPY-6005: cannot connect to oracle.internal:1521")

    with pytest.raises(VectorStoreUnavailableError) as err:
        call(os_.OracleStore(Down(), table="chunks"))
    assert "oracle.internal" not in str(err.value)  # the host goes to the log only


def test_a_failing_statement_becomes_vector_store_unavailable(db: FakeDb) -> None:
    db.fail = oracledb.DatabaseError("ORA-00942: table or view does not exist")
    with pytest.raises(VectorStoreUnavailableError):
        os_.OracleStore(db, table="chunks").count("ws")


# ── settings and factory ───────────────────────────────────────────────────────


@pytest.fixture
def fake_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    made: list[dict[str, Any]] = []

    def create_pool(**kw: Any) -> FakeDb:
        made.append(kw)
        db = FakeDb()
        db.on("FROM user_objects", ["object_name"], [])
        return db

    monkeypatch.setattr(os_.oracledb, "create_pool", create_pool)
    yield made


def test_from_settings_builds_the_pool_and_the_schema(
    monkeypatch: pytest.MonkeyPatch, fake_pool: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(settings, "oracle_dsn", "db.example:1521/FREEPDB1")
    monkeypatch.setattr(settings, "oracle_table", "my_chunks")
    s = os_.OracleStore.from_settings()
    (kw,) = fake_pool
    assert kw["dsn"] == "db.example:1521/FREEPDB1" and kw["max"] == settings.oracle_pool_max
    assert kw["password"] == settings.oracle_password.get_secret_value()
    assert s.table == "my_chunks" and s.dim == settings.embedding_dim
    assert len(s.pool.statements("^CREATE")) == 4


def test_from_settings_reports_an_unreachable_database(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**kw: Any) -> None:
        raise oracledb.OperationalError("DPY-6005: cannot connect")

    monkeypatch.setattr(os_.oracledb, "create_pool", refuse)
    with pytest.raises(VectorStoreUnavailableError):
        os_.OracleStore.from_settings()
