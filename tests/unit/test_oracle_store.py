"""The Oracle store without a database: query building, the schema file, fusion and errors.

A fake pool records every statement and answers the ones a test cares about. What only a real
database can show (the SQL parses, the indexes work, ranking) is the contract suite's job, on
Oracle Database Free in CI's ``oracle`` job (tests/integration/test_vector_store_contract.py).
"""

import array
import re
import sys
from collections.abc import Callable, Iterator
from datetime import date, datetime
from typing import Any

import pytest

oracledb = pytest.importorskip("oracledb", reason="uv sync --extra extensions")

from taxlens.config import settings  # noqa: E402
from taxlens.retrieval import oracle_store as os_  # noqa: E402
from taxlens.retrieval.base import (  # noqa: E402
    ChunkRecord,
    SearchFilters,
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


# ── Oracle Text queries ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("194J", "{194j}"),
        ("TDS on professional fees", "{tds} ACCUM {professional} ACCUM {fees}"),
        ("deduction u/s 80C", "{deduction} ACCUM {80c}"),  # "u" and "s" are too short
        ("Income-tax Act, 1961", "{income} ACCUM {tax} ACCUM {act} ACCUM {1961}"),
        ("fees fees FEES", "{fees}"),
        ("NOT about NEAR", "{near}"),  # operators are plain words; "not", "about" are stop words
        ("a {b} c}%$ d_e", None),  # braces, wildcards and underscores never reach a term
        ("the and of", None),
        ("", None),
    ],
)
def test_oracle_text_query_escapes_every_term(text: str, query: str | None) -> None:
    assert os_.to_oracle_text_query(text) == query


def test_oracle_text_query_keeps_at_most_max_terms() -> None:
    q = os_.to_oracle_text_query(" ".join(f"w{i}" for i in range(100)))
    assert q is not None and q.count("ACCUM") == os_.MAX_QUERY_TERMS - 1


# ── filters ────────────────────────────────────────────────────────────────────


def test_where_clause_binds_every_value() -> None:
    binds = os_.Binds()
    where = os_.where_clause(
        binds,
        ["a", "b"],
        SearchFilters(
            doc_types=["act", "circular"],
            act="Income-tax Act, 1961",
            sections=["80C"],
            issued_after=date(2025, 3, 15),
        ),
        sections=["194J"],
    )
    assert where == (
        "workspace_id IN (:b0, :b1) AND suspicious = FALSE AND doc_type IN (:b2, :b3) "
        "AND act = :b4 AND section IN (:b5) AND issued_on >= :b6 AND section IN (:b7)"
    )
    assert list(binds.values.values()) == [
        "a",
        "b",
        "act",
        "circular",
        "Income-tax Act, 1961",
        "80C",
        date(2025, 3, 15),
        "194J",
    ]


def test_where_clause_defaults_and_edge_cases() -> None:
    binds = os_.Binds()
    assert os_.where_clause(binds, ["a"], None) == "workspace_id IN (:b0) AND suspicious = FALSE"
    flagged = os_.where_clause(os_.Binds(), ["a"], SearchFilters(include_suspicious=True))
    assert "suspicious" not in flagged
    none = os_.where_clause(os_.Binds(), ["a"], SearchFilters(doc_types=[], sections=[]))
    assert none.count("1 = 0") == 2  # an empty list matches nothing, as in Pinecone
    with pytest.raises(ValueError, match="workspace_ids"):
        os_.where_clause(os_.Binds(), [], None)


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


def test_deletes_are_scoped_and_committed(db: FakeDb, store: os_.OracleStore) -> None:
    db.on("^DELETE .* document_id", [], [(), (), ()])  # three rows deleted
    assert store.delete_document(document_id="doc", workspace_id="ws") == 3
    store.delete_namespace("ws")
    (doc_sql, doc_binds), (ws_sql, ws_binds) = db.statements("^DELETE")
    assert doc_sql == "DELETE FROM chunks WHERE workspace_id = :w AND document_id = :d"
    assert doc_binds == {"w": "ws", "d": "doc"}
    assert ws_sql == "DELETE FROM chunks WHERE workspace_id = :w" and ws_binds == {"w": "ws"}
    assert db.commits == 2


# ── reads ──────────────────────────────────────────────────────────────────────


def ids_of(*rows: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    return [(r[0],) for r in rows]


def answer_rows(*rows: tuple[Any, ...]) -> Callable[[dict[str, Any]], list[tuple[Any, ...]]]:
    """Answers the load query with the rows whose ids were asked for."""
    by_id = {r[0]: r for r in rows}
    return lambda binds: [by_id[v] for v in binds.values() if v in by_id]


def test_hybrid_search_fuses_the_legs_and_loads_the_hits_once(
    db: FakeDb, store: os_.OracleStore
) -> None:
    a, b, c = row("ws", "d", 0, "A"), row("ws", "d", 1, "B"), row("ws", "d", 2, "C")
    db.on("VECTOR_DISTANCE", ["id"], ids_of(a, b, c))
    db.on("CONTAINS", ["id"], ids_of(c, b))
    db.on("WHERE id IN", list(os_.HIT_COLUMNS), answer_rows(a, b, c))
    found = store.hybrid_search(
        query_text="professional fees", query_vector=[1.0, 0, 0, 0], workspace_ids=["ws"], k=2
    )
    # b: ranks 2 and 2; c: 3 and 1; a: 1 only. RRF: c (1/63+1/61) ~ b (2/62) > a (1/61).
    assert [h.content for h in found] == ["C", "B"]
    assert found[0].score > found[1].score
    assert len(db.statements("WHERE id IN")) == 1
    sem_sql, sem_binds = db.statements("VECTOR_DISTANCE")[0]
    assert "FETCH APPROX FIRST 40 ROWS ONLY" in sem_sql
    assert sem_binds["b1"] == array.array("f", [1.0, 0, 0, 0])
    kw_sql, kw_binds = db.statements("CONTAINS")[0]
    assert "ORDER BY SCORE(1) DESC" in kw_sql
    assert kw_binds["b1"] == "{professional} ACCUM {fees}"


def test_a_query_of_stop_words_runs_the_semantic_leg_only(
    db: FakeDb, store: os_.OracleStore
) -> None:
    a = row("ws", "d", 0)
    db.on("VECTOR_DISTANCE", ["id"], ids_of(a))
    db.on("WHERE id IN", list(os_.HIT_COLUMNS), answer_rows(a))
    found = store.hybrid_search(
        query_text="is it the one", query_vector=[1.0, 0, 0, 0], workspace_ids=["ws"]
    )
    assert [h.chunk_id for h in found] == ["d#00000"]
    assert db.statements("CONTAINS") == []


def test_a_named_section_adds_a_boost_with_half_the_vote(
    db: FakeDb, store: os_.OracleStore
) -> None:
    others = [row("ws", "d", n) for n in range(1, 6)]
    target = row("ws", "d", 9, section="194J")

    def legs(binds: dict[str, Any]) -> list[tuple[Any, ...]]:
        if "194J" in binds.values():  # the boost legs: the section's chunk only
            return ids_of(target)
        return ids_of(*others, target)  # the main legs rank it last

    db.on("VECTOR_DISTANCE|CONTAINS", ["id"], legs)
    db.on("WHERE id IN", list(os_.HIT_COLUMNS), answer_rows(*others, target))
    found = store.hybrid_search(
        query_text="TDS u/s 194J", query_vector=[1.0, 0, 0, 0], workspace_ids=["ws"], k=3
    )
    assert found[0].chunk_id == "d#00009"
    assert len(db.statements("VECTOR_DISTANCE")) == 2 and len(db.statements("CONTAINS")) == 2
    boost_sql, _ = db.statements("VECTOR_DISTANCE")[1]
    assert "FETCH APPROX FIRST 10 ROWS ONLY" in boost_sql


def test_no_boost_when_disabled_or_sections_are_filtered(db: FakeDb) -> None:
    off = os_.OracleStore(db, table="chunks", section_boost=False)
    off.hybrid_search(query_text="194J", query_vector=[1.0], workspace_ids=["ws"])
    on = os_.OracleStore(db, table="chunks")
    on.hybrid_search(
        query_text="194J",
        query_vector=[1.0],
        workspace_ids=["ws"],
        filters=SearchFilters(sections=["194J"]),
    )
    assert len(db.statements("VECTOR_DISTANCE")) == 2  # one main leg per search, no boost


def test_no_workspaces_means_no_query(db: FakeDb, store: os_.OracleStore) -> None:
    assert store.hybrid_search(query_text="q", query_vector=[1.0], workspace_ids=[]) == []
    assert db.executed == []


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
        lambda s: s.hybrid_search(query_text="q", query_vector=[1.0], workspace_ids=["ws"]),
        lambda s: s.document_chunks(document_id="d", workspace_id="ws"),
        lambda s: s.document_count(document_id="d", workspace_id="ws"),
        lambda s: s.count("ws"),
        lambda s: s.delete_document(document_id="d", workspace_id="ws"),
        lambda s: s.delete_namespace("ws"),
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


@pytest.fixture
def oracle_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from taxlens.retrieval.factory import get_vector_store

    monkeypatch.setattr(settings, "vector_backend", "oracle")
    get_vector_store.cache_clear()
    yield
    get_vector_store.cache_clear()


@pytest.mark.usefixtures("oracle_settings", "fake_pool")
def test_the_factory_builds_an_oracle_store() -> None:
    from taxlens.retrieval.factory import get_vector_store

    store = get_vector_store()
    assert isinstance(store, os_.OracleStore)
    assert store.table == settings.oracle_table
    assert store.section_boost is settings.section_boost


@pytest.mark.usefixtures("oracle_settings")
def test_the_factory_says_how_to_install_the_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    from taxlens.retrieval.factory import get_vector_store

    monkeypatch.setitem(sys.modules, "oracledb", None)  # as if it weren't installed
    monkeypatch.delitem(sys.modules, "taxlens.retrieval.oracle_store")
    with pytest.raises(RuntimeError, match="uv sync --extra extensions"):
        get_vector_store()


def test_oracle_needs_no_keyword_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from taxlens import warmup
    from taxlens.api.routes import health as health_routes
    from taxlens.llm import embeddings

    loaded: list[str] = []
    monkeypatch.setattr(settings, "vector_backend", "oracle")
    monkeypatch.setattr(embeddings, "get_embedder", lambda: loaded.append("dense"))
    monkeypatch.setattr(embeddings, "get_sparse_embedder", lambda: loaded.append("sparse"))
    monkeypatch.setattr(embeddings, "get_bm25_embedder", lambda: loaded.append("bm25"))
    monkeypatch.setattr(embeddings, "embed_sparse", lambda t: loaded.append("sparse"))
    monkeypatch.setattr(embeddings, "embed_bm25", lambda t: loaded.append("bm25"))
    monkeypatch.setattr("taxlens.security.pii.get_masker", lambda: None)
    health_routes.check_models()
    warmup.STEPS["sparse model"]()
    assert loaded == ["dense"]
