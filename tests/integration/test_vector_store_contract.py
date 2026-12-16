"""The VectorStore contract: the same tests for every backend (docs/09-extensions.md § 9.1).

    uv run pytest tests/integration/test_vector_store_contract.py -q                 # local ones
    uv run pytest -m integration tests/integration/test_vector_store_contract.py -q  # + Pinecone

``backend_factory`` (tests/conftest.py) builds each backend in ``VECTOR_BACKENDS`` on throwaway
storage and skips it when its service or key is missing. The store is shared by the module, so
every test writes to workspaces of its own. Pinecone is eventually consistent: reads that follow a
write are retried until they pass or ``settle_seconds`` runs out.
"""

import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import date
from functools import cache
from typing import Any

import pytest

from taxlens.llm.embeddings import embed_query, embed_texts
from taxlens.retrieval.base import ChunkRecord, SearchFilters, SearchHit, chunk_id
from tests.conftest import VECTOR_BACKENDS, Backend

pytestmark = pytest.mark.slow  # the dense model (and each backend's keyword model) is loaded

POLL_SECONDS = 2.0

S194J = (
    "Section 194J: Fees for professional or technical services. Any person paying fees for "
    "professional services to a resident shall deduct tax at source."
)
S194C = (
    "Section 194C: Payments to contractors. Any person paying a resident contractor for carrying "
    "out any work shall deduct tax at source."
)
S80C = (
    "Section 80C: Deduction in respect of life insurance premia, contributions to provident fund "
    "and subscription to certain equity shares."
)
GST = (
    "Notification No. 12/2017-Central Tax (Rate): exemption for services by way of pure labour "
    "contracts and services provided by a zoo."
)


@pytest.fixture(params=VECTOR_BACKENDS)
def backend(request: pytest.FixtureRequest, backend_factory: Callable[[str], Backend]) -> Backend:
    return backend_factory(request.param)


def new_id(kind: str) -> str:
    return f"{kind}-{uuid.uuid4().hex[:10]}"


@cache
def _vector(text: str) -> tuple[float, ...]:
    return tuple(embed_texts([text])[0])


def chunk(
    workspace_id: str,
    document_id: str,
    n: int,
    text: str,
    *,
    doc_type: str = "act",
    **fields: Any,
) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id(document_id, n),
        workspace_id=workspace_id,
        document_id=document_id,
        content=text,
        embedding=list(_vector(text)),
        doc_type=doc_type,
        **fields,
    )


def eventually[T](backend: Backend, check: Callable[[], T]) -> T:
    """``check()``, retried on AssertionError until ``backend.settle_seconds`` has passed."""
    deadline = time.monotonic() + backend.settle_seconds
    while True:
        try:
            return check()
        except AssertionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(POLL_SECONDS)


def put(backend: Backend, *chunks: ChunkRecord) -> None:
    """Upsert, then wait until every chunk can be listed."""
    backend.store.upsert(list(chunks))
    for (ws, doc), n in Counter((c.workspace_id, c.document_id) for c in chunks).items():

        def visible(ws: str = ws, doc: str = doc, n: int = n) -> None:
            assert len(backend.store.document_chunks(document_id=doc, workspace_id=ws)) >= n

        eventually(backend, visible)


def hits(backend: Backend, query: str, workspace_ids: list[str], **kw: Any) -> list[SearchHit]:
    result: list[SearchHit] = backend.store.hybrid_search(
        query_text=query, query_vector=embed_query(query), workspace_ids=workspace_ids, **kw
    )
    return result


def ids(backend: Backend, query: str, workspace_ids: list[str], **kw: Any) -> list[str]:
    return [h.chunk_id for h in hits(backend, query, workspace_ids, **kw)]


def chunk_ids(backend: Backend, document_id: str, workspace_id: str) -> list[str]:
    found = backend.store.document_chunks(document_id=document_id, workspace_id=workspace_id)
    return [h.chunk_id for h in found]


# ── isolation ──────────────────────────────────────────────────────────────────


def test_a_workspace_sees_only_its_own_chunks(backend: Backend) -> None:
    a, b, doc = new_id("ws"), new_id("ws"), new_id("doc")
    put(backend, chunk(a, doc, 0, S80C, section="80C"))

    def found_in_a() -> None:
        assert ids(backend, "80C deduction limit", [a]) == [chunk_id(doc, 0)]

    eventually(backend, found_in_a)
    assert ids(backend, "80C deduction limit", [b]) == []
    assert ids(backend, "80C deduction limit", []) == []
    both = hits(backend, "80C deduction limit", [b, a])
    assert [h.metadata["workspace_id"] for h in both] == [a]
    assert chunk_ids(backend, doc, b) == []


def test_the_same_chunk_id_in_two_workspaces_stays_two_chunks(backend: Backend) -> None:
    a, b, doc = new_id("ws"), new_id("ws"), new_id("doc")
    put(backend, chunk(a, doc, 0, S194J), chunk(b, doc, 0, S194C))

    def contents(ws: str) -> list[str]:
        return [h.content for h in backend.store.document_chunks(document_id=doc, workspace_id=ws)]

    assert contents(a) == [S194J] and contents(b) == [S194C]
    assert backend.store.delete_document(document_id=doc, workspace_id=a) == 1

    def only_b_left() -> None:
        assert contents(a) == [] and contents(b) == [S194C]

    eventually(backend, only_b_left)


# ── ranking ────────────────────────────────────────────────────────────────────


def test_keyword_match_on_a_section_id_ranks_first(backend: Backend) -> None:
    ws, act, gst = new_id("ws"), new_id("ita"), new_id("gst")
    put(
        backend,
        chunk(ws, act, 0, S194J, section="194J"),
        chunk(ws, act, 1, S194C, section="194C"),
        chunk(ws, act, 2, S80C, section="80C"),
        chunk(ws, gst, 0, GST, doc_type="notification"),
    )

    def ranked() -> None:
        top = hits(backend, "194J", [ws], k=1)
        assert [h.metadata["section"] for h in top] == ["194J"]
        assert ids(backend, "TDS on professional fees", [ws])[0] == chunk_id(act, 0)
        assert ids(backend, "deduction for life insurance premium u/s 80C", [ws])[0] == chunk_id(
            act, 2
        )

    eventually(backend, ranked)
    assert len(hits(backend, "tax", [ws], k=2)) == 2


# ── filters ────────────────────────────────────────────────────────────────────


def test_suspicious_chunks_are_excluded_unless_asked_for(backend: Backend) -> None:
    ws, doc = new_id("ws"), new_id("doc")
    put(
        backend,
        chunk(ws, doc, 0, S194J, section="194J"),
        chunk(ws, doc, 1, S194C, section="194C", suspicious=True),
    )

    def filtered() -> None:
        assert chunk_id(doc, 1) in ids(
            backend, "contractors", [ws], filters=SearchFilters(include_suspicious=True)
        )

    eventually(backend, filtered)
    assert ids(backend, "contractors", [ws]) == [chunk_id(doc, 0)]


def test_filters_on_doc_type_act_section_and_issue_date(backend: Backend) -> None:
    ws, doc = new_id("ws"), new_id("doc")
    put(
        backend,
        chunk(ws, doc, 0, S194J, act="Income-tax Act, 1961", section="194J"),
        chunk(ws, doc, 1, S80C, act="Income-tax Act, 1961", section="80C"),
        chunk(ws, doc, 2, GST, doc_type="notification", issued_on=date(2017, 6, 28)),
        chunk(ws, doc, 3, S194C, doc_type="circular", issued_on=date(2025, 3, 15)),
    )
    query = "tax on fees and services"

    def every_filter() -> None:
        assert sorted(ids(backend, query, [ws])) == [chunk_id(doc, n) for n in range(4)]
        assert ids(backend, query, [ws], filters=SearchFilters(doc_types=["notification"])) == [
            chunk_id(doc, 2)
        ]
        by_act = SearchFilters(act="Income-tax Act, 1961")
        assert sorted(ids(backend, query, [ws], filters=by_act)) == [
            chunk_id(doc, 0),
            chunk_id(doc, 1),
        ]
        by_section = SearchFilters(sections=["80C", "194C"])
        assert ids(backend, query, [ws], filters=by_section) == [chunk_id(doc, 1)]
        since = SearchFilters(issued_after=date(2025, 3, 15))  # inclusive
        assert ids(backend, query, [ws], filters=since) == [chunk_id(doc, 3)]
        both = SearchFilters(doc_types=["notification", "circular"], issued_after=date(2017, 1, 1))
        assert sorted(ids(backend, query, [ws], filters=both)) == [
            chunk_id(doc, 2),
            chunk_id(doc, 3),
        ]

    eventually(backend, every_filter)


# ── writes ─────────────────────────────────────────────────────────────────────


def test_upsert_is_idempotent_and_replaces_the_chunk(backend: Backend) -> None:
    ws, doc = new_id("ws"), new_id("doc")
    put(backend, chunk(ws, doc, 0, S194J), chunk(ws, doc, 1, S194C))
    put(backend, chunk(ws, doc, 0, S194J), chunk(ws, doc, 1, S80C, section="80C"))

    def replaced() -> None:
        found = backend.store.document_chunks(document_id=doc, workspace_id=ws)
        assert [(h.chunk_id, h.content) for h in found] == [
            (chunk_id(doc, 0), S194J),
            (chunk_id(doc, 1), S80C),
        ]
        assert found[1].metadata["section"] == "80C"

    eventually(backend, replaced)


def test_document_chunks_lists_one_document_in_order_with_its_metadata(backend: Backend) -> None:
    ws, doc = new_id("ws"), new_id("doc")
    other = doc + "0"  # its ids start with the same characters: "<doc>0#…"
    put(
        backend,
        *[
            chunk(ws, doc, n, text, page=n + 1)
            for n, text in reversed(list(enumerate([S194J, S194C])))
        ],
        chunk(ws, doc, 2, S80C, section="80C", issued_on=date(2024, 4, 1), suspicious=True),
        chunk(ws, other, 0, GST),
    )
    found = backend.store.document_chunks(document_id=doc, workspace_id=ws)
    assert [h.chunk_id for h in found] == [chunk_id(doc, n) for n in range(3)]
    assert {h.document_id for h in found} == {doc} and {h.score for h in found} == {0.0}
    assert found[0].metadata["page"] == 1 and found[0].metadata["workspace_id"] == ws
    last = found[2].metadata
    assert last["suspicious"] is True and last["issued_on"] == "2024-04-01"
    assert last["section"] == "80C" and last["doc_type"] == "act"


def test_delete_document_removes_all_its_chunks_and_nothing_else(backend: Backend) -> None:
    ws, doc, keep = new_id("ws"), new_id("doc"), new_id("doc")
    put(
        backend,
        *[chunk(ws, doc, n, text) for n, text in enumerate([S194J, S194C, S80C])],
        chunk(ws, keep, 0, GST, doc_type="notification"),
    )
    assert backend.store.delete_document(document_id=doc, workspace_id=ws) == 3

    def gone() -> None:
        assert chunk_ids(backend, doc, ws) == []
        assert ids(backend, "professional fees contractors", [ws], filters=None) == [
            chunk_id(keep, 0)
        ]

    eventually(backend, gone)
    assert backend.store.delete_document(document_id=doc, workspace_id=ws) == 0


def test_delete_namespace_removes_one_workspace(backend: Backend) -> None:
    a, b, doc = new_id("ws"), new_id("ws"), new_id("doc")
    put(backend, chunk(a, doc, 0, S194J), chunk(b, doc, 0, S194J))
    backend.store.delete_namespace(a)

    def a_gone() -> None:
        assert chunk_ids(backend, doc, a) == []
        assert ids(backend, "professional fees", [a, b]) == [chunk_id(doc, 0)]
        assert [h.metadata["workspace_id"] for h in hits(backend, "fees", [a, b])] == [b]

    eventually(backend, a_gone)
