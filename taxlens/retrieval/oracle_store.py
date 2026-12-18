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

import array
import logging
import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from itertools import batched
from pathlib import Path
from typing import Any

import oracledb

from taxlens.config import settings
from taxlens.retrieval.base import (
    ChunkRecord,
    SearchFilters,
    SearchHit,
    VectorStoreUnavailableError,
)
from taxlens.retrieval.fusion import rrf_fuse
from taxlens.retrieval.query_parser import section_refs_in

log = logging.getLogger(__name__)

UNAVAILABLE = "The search index is unavailable right now; try again in a moment"
SCHEMA_FILE = Path(__file__).with_name("oracle_schema.sql")
UPSERT_BATCH = 100
LEG_TOP_K = 40  # rows per semantic / keyword leg, before fusion
BOOST_TOP_K = 10  # as in the Pinecone and Qdrant stores
MAX_QUERY_TERMS = 32
# A table name goes into SQL text (identifiers can't be bound), so it is checked first. Index
# names add up to 4 characters to it, and Oracle allows 128.
TABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,99}")

# Oracle Text's default English stoplist (CTXSYS.DEFAULT_STOPLIST). Those words are not indexed,
# so they are left out of the query: one alone would match nothing.
STOPWORDS = frozenset(
    """a about after all also an and any are as at be because been but by can co corp could for
    from had has have he her his if in inc into is it its last more most mr mrs ms mz no not of on
    one only or other out over s says she so some such than that the their there they this to up
    was we were when which who will with would""".split()
)
_TERM = re.compile(r"[^\W_]+")  # letters and digits; everything else separates terms

COLUMNS = (
    "id",
    "chunk_id",
    "workspace_id",
    "document_id",
    "content",
    "embedding",
    "doc_type",
    "act",
    "section",
    "heading",
    "title",
    "circular_no",
    "notification_no",
    "issued_on",
    "page",
    "source_url",
    "suspicious",
)
# What a hit's metadata carries: the Pinecone/Qdrant layout (every ChunkRecord field but the id,
# the text and the vector), so callers can't tell the backends apart.
METADATA_COLUMNS = tuple(c for c in COLUMNS if c not in {"id", "chunk_id", "content", "embedding"})
HIT_COLUMNS = ("id", "chunk_id", "content", *METADATA_COLUMNS)


def row_id(workspace_id: str, chunk_id: str) -> str:
    """A stable UUID per (workspace, chunk), the same as Qdrant's point id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{workspace_id}/{chunk_id}"))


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


# ── queries ─────────────────────────────────────────────────────────────────


def to_oracle_text_query(text: str) -> str | None:
    """An Oracle Text query for free text, or ``None`` when no term is left.

    Each term is wrapped in braces, which makes Oracle Text read it literally: no operators
    (``AND``, ``NOT``, ``ABOUT``...), no special characters (``-``, ``%``, ``$``). The terms are
    joined with ``ACCUM``, so a chunk matching more of them scores higher, as in BM25. Braces never
    reach a term: only letters and digits do, and stop words and single characters are dropped.
    """
    terms = dict.fromkeys(
        t for t in (m.lower() for m in _TERM.findall(text)) if len(t) > 1 and t not in STOPWORDS
    )
    picked = list(terms)[:MAX_QUERY_TERMS]
    return " ACCUM ".join(f"{{{t}}}" for t in picked) or None


class Binds:
    """Numbered bind variables for one statement: identifiers stay in the SQL, values never do."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def add(self, value: Any) -> str:
        name = f"b{len(self.values)}"
        self.values[name] = value
        return f":{name}"

    def in_list(self, values: Sequence[Any]) -> str:
        return "(" + ", ".join(self.add(v) for v in values) + ")"


def where_clause(
    binds: Binds,
    workspace_ids: Sequence[str],
    filters: SearchFilters | None,
    *,
    sections: Sequence[str] = (),
) -> str:
    """The workspaces (always) and the ``SearchFilters``, all of which must hold. Suspicious
    chunks are left out unless asked for; ``issued_after`` is inclusive, as in Pinecone.
    ``sections`` adds the section boost's condition."""
    f = filters or SearchFilters()
    if not workspace_ids:
        raise ValueError("workspace_ids must not be empty")
    conds = [f"workspace_id IN {binds.in_list(workspace_ids)}"]
    if not f.include_suspicious:
        conds.append("suspicious = FALSE")
    if f.doc_types is not None:
        conds.append(f"doc_type IN {binds.in_list(f.doc_types)}" if f.doc_types else "1 = 0")
    if f.act is not None:
        conds.append(f"act = {binds.add(f.act)}")
    if f.sections is not None:
        conds.append(f"section IN {binds.in_list(f.sections)}" if f.sections else "1 = 0")
    if f.issued_after is not None:
        conds.append(f"issued_on >= {binds.add(f.issued_after)}")
    if sections:
        conds.append(f"section IN {binds.in_list(sections)}")
    return " AND ".join(conds)


def _vector(values: Sequence[float]) -> array.array[float]:
    return array.array("f", values)


def _row_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """The hit metadata Pinecone and Qdrant return: no nulls, ``issued_on`` an ISO date."""
    meta: dict[str, Any] = {}
    for key in METADATA_COLUMNS:
        value = row[key]
        if value is None:
            continue
        if isinstance(value, datetime):
            value = value.date()
        if isinstance(value, date):
            value = value.isoformat()
        elif key == "page":
            value = int(value)
        elif key == "suspicious":
            value = bool(value)
        meta[key] = value
    return meta


def _hit(row: dict[str, Any], score: float) -> SearchHit:
    return SearchHit(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        content=row["content"],
        score=score,
        metadata=_row_metadata(row),
    )


def _lobs_as_text(cursor: Any, metadata: Any) -> Any:
    """Fetch CLOBs as ``str`` in the same round trip (chunks are small), not as LOB locators."""
    if metadata.type_code is oracledb.DB_TYPE_CLOB:
        return cursor.var(oracledb.DB_TYPE_LONG, arraysize=cursor.arraysize)
    return None


@contextmanager
def _oracle_call() -> Iterator[None]:
    """Whatever the driver raises becomes one error the API answers with a 503. The original
    names the database, so it goes to the log only."""
    try:
        yield
    except (oracledb.Error, OSError) as exc:
        log.warning("Oracle failed: %s: %s", type(exc).__name__, str(exc)[:300])
        raise VectorStoreUnavailableError(UNAVAILABLE) from exc


@cache
def _statements(table: str) -> dict[str, str]:
    """The fixed statements for one table."""
    data = [c for c in COLUMNS if c != "id"]
    updates = [c for c in data if c not in {"workspace_id", "chunk_id"}]
    select = ", ".join(f":{c} AS {c}" for c in COLUMNS)
    return {
        "merge": (
            f"MERGE INTO {table} t USING (SELECT {select} FROM dual) s ON (t.id = s.id) "  # noqa: S608
            f"WHEN MATCHED THEN UPDATE SET {', '.join(f't.{c} = s.{c}' for c in updates)} "
            f"WHEN NOT MATCHED THEN INSERT ({', '.join(COLUMNS)}) "
            f"VALUES ({', '.join(f's.{c}' for c in COLUMNS)})"
        ),
        "document": (
            f"SELECT {', '.join(HIT_COLUMNS)} FROM {table} "  # noqa: S608
            "WHERE workspace_id = :w AND document_id = :d"
        ),
        "document_count": (
            f"SELECT COUNT(*) FROM {table} WHERE workspace_id = :w AND document_id = :d"  # noqa: S608
        ),
        "delete_document": f"DELETE FROM {table} WHERE workspace_id = :w AND document_id = :d",  # noqa: S608
        "delete_workspace": f"DELETE FROM {table} WHERE workspace_id = :w",  # noqa: S608
        "count": f"SELECT COUNT(*) FROM {table} WHERE workspace_id = :w",  # noqa: S608
        "ping": f"SELECT COUNT(*) FROM {table} WHERE 1 = 0",  # noqa: S608
    }


class OracleStore:
    def __init__(
        self,
        pool: Any,
        *,
        table: str = "chunks",
        dim: int = 384,
        section_boost: bool = True,
    ) -> None:
        """``pool`` is an ``oracledb`` connection pool (anything with ``acquire()``). Call
        ``ensure_schema()`` before the first write (``from_settings`` does)."""
        self.pool = pool
        self.table = check_table_name(table)
        self.dim = dim
        self.section_boost = section_boost
        self.sql = _statements(self.table)

    @classmethod
    def from_settings(cls) -> "OracleStore":
        with _oracle_call():
            pool = oracledb.create_pool(
                user=settings.oracle_user,
                password=settings.oracle_password.get_secret_value(),
                dsn=settings.oracle_dsn,
                min=1,
                max=settings.oracle_pool_max,
                increment=1,
            )
        store = cls(
            pool,
            table=settings.oracle_table,
            dim=settings.embedding_dim,
            section_boost=settings.section_boost,
        )
        with _oracle_call():
            store.ensure_schema()
        return store

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        with _oracle_call(), self.pool.acquire() as conn, conn.cursor() as cur:
            cur.outputtypehandler = _lobs_as_text
            yield cur

    def ensure_schema(self) -> list[str]:
        """Create the table and its indexes unless they exist (see ``ensure_schema``)."""
        with self.pool.acquire() as conn:
            return ensure_schema(conn, self.table, self.dim)

    # ── writes ──────────────────────────────────────────────────────────────

    def upsert(self, chunks: Sequence[ChunkRecord]) -> None:
        """``MERGE`` the chunks in batches and commit once: the text index syncs on commit, so the
        chunks are searchable when the call returns (as in Qdrant, unlike Pinecone)."""
        if not chunks:
            return
        rows = [
            {
                "id": row_id(c.workspace_id, c.id),
                "chunk_id": c.id,
                "workspace_id": c.workspace_id,
                "document_id": c.document_id,
                "content": c.content,
                "embedding": _vector(c.embedding),
                "doc_type": c.doc_type,
                "act": c.act,
                "section": c.section,
                "heading": c.heading,
                "title": c.title,
                "circular_no": c.circular_no,
                "notification_no": c.notification_no,
                "issued_on": c.issued_on,
                "page": c.page,
                "source_url": c.source_url,
                "suspicious": bool(c.suspicious),
            }
            for c in chunks
        ]
        with _oracle_call(), self.pool.acquire() as conn, conn.cursor() as cur:
            for batch in batched(rows, UPSERT_BATCH):
                # Without types, a batch whose first row has a None would bind that column as
                # text, and the CLOB / VECTOR / DATE ones need theirs anyway.
                cur.setinputsizes(
                    content=oracledb.DB_TYPE_CLOB,
                    embedding=oracledb.DB_TYPE_VECTOR,
                    issued_on=oracledb.DB_TYPE_DATE,
                    page=oracledb.DB_TYPE_NUMBER,
                    suspicious=oracledb.DB_TYPE_BOOLEAN,
                )
                cur.executemany(self.sql["merge"], list(batch))
            conn.commit()

    def delete_document(self, *, document_id: str, workspace_id: str) -> int:
        """Delete the document's rows (in that workspace only); returns how many there were."""
        return self._delete(self.sql["delete_document"], w=workspace_id, d=document_id)

    def delete_namespace(self, workspace_id: str) -> None:
        """Delete every row of one workspace (the equivalent of a Pinecone namespace)."""
        self._delete(self.sql["delete_workspace"], w=workspace_id)

    def _delete(self, sql: str, **binds: str) -> int:
        with _oracle_call(), self.pool.acquire() as conn, conn.cursor() as cur:
            cur.execute(sql, binds)
            deleted = int(cur.rowcount)
            conn.commit()
        return deleted

    # ── reads ───────────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        workspace_ids: Sequence[str],
        k: int = 8,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        """A semantic and a keyword leg, fused with RRF in Python; then one query loads the hits.

        When the question names a section, the same two legs limited to those sections are fused
        too, and that list is fused with the main one. As in the Pinecone and Qdrant stores, the
        boost gets half of the vote, so an exact section match lands near the top.
        """
        workspaces = list(dict.fromkeys(workspace_ids))
        if not workspaces:
            return []
        qvec = _vector(query_vector)
        text_query = to_oracle_text_query(query_text)
        with self._cursor() as cur:
            fused = rrf_fuse(*self._legs(cur, qvec, text_query, workspaces, filters, LEG_TOP_K))
            refs = section_refs_in(query_text) if self.section_boost else []
            if refs and not (filters and filters.sections):
                legs = self._legs(cur, qvec, text_query, workspaces, filters, BOOST_TOP_K, refs)
                fused = rrf_fuse([i for i, _ in fused], [i for i, _ in rrf_fuse(*legs)])
            fused = fused[:k]
            rows = self._rows(cur, [i for i, _ in fused])
        return [_hit(rows[i], score) for i, score in fused if i in rows]

    def _legs(
        self,
        cur: Any,
        qvec: array.array[float],
        text_query: str | None,
        workspaces: Sequence[str],
        filters: SearchFilters | None,
        limit: int,
        sections: Sequence[str] = (),
    ) -> list[list[str]]:
        """The semantic leg, plus the keyword one unless the query has no terms left."""
        binds = Binds()
        where = where_clause(binds, workspaces, filters, sections=sections)
        q = binds.add(qvec)
        cur.execute(
            f"SELECT id FROM {self.table} WHERE {where} "  # noqa: S608
            f"ORDER BY VECTOR_DISTANCE(embedding, {q}, COSINE) "
            f"FETCH APPROX FIRST {int(limit)} ROWS ONLY",
            binds.values,
        )
        legs = [[r[0] for r in cur.fetchall()]]
        if text_query is not None:
            binds = Binds()
            where = where_clause(binds, workspaces, filters, sections=sections)
            cur.execute(
                f"SELECT id FROM {self.table} WHERE {where} "  # noqa: S608
                f"AND CONTAINS(content, {binds.add(text_query)}, 1) > 0 "
                f"ORDER BY SCORE(1) DESC FETCH FIRST {int(limit)} ROWS ONLY",
                binds.values,
            )
            legs.append([r[0] for r in cur.fetchall()])
        return legs

    def _rows(self, cur: Any, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """The hits' columns, by id, in one query."""
        if not ids:
            return {}
        binds = Binds()
        cur.execute(
            f"SELECT {', '.join(HIT_COLUMNS)} FROM {self.table} WHERE id IN {binds.in_list(ids)}",  # noqa: S608
            binds.values,
        )
        return {row["id"]: row for row in _dicts(cur)}

    def document_chunks(self, *, document_id: str, workspace_id: str) -> list[SearchHit]:
        """Every row of the document (in that workspace only), in chunk order."""
        with self._cursor() as cur:
            cur.execute(self.sql["document"], w=workspace_id, d=document_id)
            hits = [_hit(row, 0.0) for row in _dicts(cur)]
        return sorted(hits, key=lambda h: h.chunk_id)

    def document_count(self, *, document_id: str, workspace_id: str) -> int:
        """How many of the document's chunks are stored (exact: committed rows are visible)."""
        return self._count(self.sql["document_count"], w=workspace_id, d=document_id)

    def count(self, workspace_id: str) -> int:
        """Chunks in one workspace."""
        return self._count(self.sql["count"], w=workspace_id)

    def _count(self, sql: str, **binds: str) -> int:
        with self._cursor() as cur:
            cur.execute(sql, binds)
            (n,) = cur.fetchone()
        return int(n)

    def ping(self) -> None:
        """Raise unless the database answers and the table exists (``GET /ready``)."""
        with self.pool.acquire() as conn, conn.cursor() as cur:
            cur.execute(self.sql["ping"])
            cur.fetchall()


def _dicts(cur: Any) -> list[dict[str, Any]]:
    names = [d[0].lower() for d in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
