"""Cross-tenant isolation: one test per layer of docs/07-security-compliance.md § 7.3.

There is no row-level security to fall back on, so each layer is tested on its own, and each test
was seen to fail with its layer broken (the PR for day 16 lists how):

1. **API**: a member of B can't reach A's workspace or documents (403 / 404, nothing retrieved).
2. **Vector store**: a search for B never returns A's chunks, even for A's exact text.
3. **Repository**: ``get_document("B", a_id)`` is ``None``.
4. **Deletion**: deleting workspace A removes its namespace, blobs and items, keeps its audit rows
   and touches nothing of B.

The repository and API parts run in every test run. The Pinecone parts are marked
``integration`` and need ``PINECONE_API_KEY`` (``uv run pytest -m integration``).
"""

import hashlib
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.agent.graph import get_graph
from taxlens.config import settings
from taxlens.retrieval.base import ChunkRecord, VectorStore, chunk_id
from taxlens.security.auth import create_access_token
from taxlens.storage.base import Repository
from taxlens.storage.models import AuditEvent, Document, Membership, User, Workspace
from taxlens.storage.purge import purge_workspace
from taxlens.storage.sqlite_repo import SqliteRepository
from tests.fakes import FakeBlobStore, FakeVectorStore, ScriptedChatModel, wire_qa

if TYPE_CHECKING:
    from taxlens.retrieval.pinecone_store import PineconeStore

A, B = "client-a", "client-b"
SECRET = "Client A engagement: professional fees of Rs. 42,00,000 paid to Sharma & Co."


def document(workspace_id: str, name: str = "engagement") -> Document:
    return Document.new(
        workspace_id=workspace_id,
        sha256=hashlib.sha256(f"{workspace_id}/{name}".encode()).hexdigest(),
        blob_path=f"workspaces/{workspace_id}/{name}.pdf",
        doc_type="client_doc",
    )


def chunks(doc: Document, text: str, vector: list[float]) -> list[ChunkRecord]:
    return [
        ChunkRecord(
            id=chunk_id(doc.id, n),
            workspace_id=doc.workspace_id,
            document_id=doc.id,
            content=text,
            embedding=vector,
            doc_type="client_doc",
        )
        for n in range(2)
    ]


def seed(
    repo: Repository, store: VectorStore, blobs: FakeBlobStore, vector: list[float]
) -> tuple[Document, Document]:
    """Workspaces A and B, each with one indexed document; A's holds SECRET."""
    docs = []
    for ws, text in ((A, SECRET), (B, "Client B: rent of Rs. 1,20,000 a month.")):
        if repo.get_workspace(ws) is None:
            repo.create_workspace(Workspace(id=ws, name=ws))
        doc = document(ws)
        repo.create_document(doc)
        blobs.upload(doc.blob_path, b"%PDF-")
        store.upsert(chunks(doc, text, vector))
        docs.append(doc)
    return docs[0], docs[1]


# ── 1. API ───────────────────────────────────────────────────────────────────


@pytest.fixture
def user_b(make_user: Callable[..., User]) -> User:
    return make_user(email="b@example.com", workspaces=(B,))  # every scope, member of B only


@pytest.fixture
def as_b(api_app: FastAPI, user_b: User) -> TestClient:
    get_graph.cache_clear()
    token = create_access_token(user_b.id, user_b.scopes, [B])
    return TestClient(api_app, headers={"Authorization": f"Bearer {token}"})


def test_api_a_member_of_b_gets_nothing_of_a(
    as_b: TestClient,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_a, _ = seed(api_repo, api_store, api_blobs, vector=[1.0, 0.0])
    llm = ScriptedChatModel("NOT_FOUND", "NOT_FOUND")
    wire_qa(monkeypatch, api_store, llm)

    # Asking inside A is refused before anything is searched.
    r = as_b.post("/ask", json={"question": "What fees did we pay?"}, headers={"X-Workspace-Id": A})
    assert r.status_code == 403 and llm.prompts == []
    # Asking inside B, in A's words, retrieves none of A's chunks (only they mention Sharma).
    question = "Professional fees of Rs. 42,00,000 paid to the firm?"
    r = as_b.post("/ask", json={"question": question}, headers={"X-Workspace-Id": B})
    assert r.status_code == 200
    assert {c["workspace_id"] for c in r.json()["citations"]} <= {B, "public"}
    assert llm.prompts and "Sharma" not in str(llm.prompts)
    # A's document: 403 inside A, 404 from inside B.
    assert as_b.delete(f"/documents/{doc_a.id}", headers={"X-Workspace-Id": A}).status_code == 403
    assert as_b.delete(f"/documents/{doc_a.id}", headers={"X-Workspace-Id": B}).status_code == 404
    assert api_repo.get_document(A, doc_a.id) == doc_a
    assert api_store.count(A) == 2


def test_api_a_removed_member_loses_access_before_the_token_expires(
    as_b: TestClient, api_repo: SqliteRepository, user_b: User
) -> None:
    api_repo.remove_member(user_b.id, B)
    r = as_b.delete("/documents/anything", headers={"X-Workspace-Id": B})
    assert r.status_code == 403


# ── 2. vector store ──────────────────────────────────────────────────────────


def upsert_both(store: VectorStore, vector: list[float]) -> None:
    """A's and B's chunks, all with the same vector: only the namespace tells them apart."""
    store.upsert(chunks(document(A), SECRET, vector))
    store.upsert(chunks(document(B), "Client B: rent of Rs. 1,20,000 a month.", vector))


def test_store_a_search_for_b_never_returns_a(vector_store: FakeVectorStore) -> None:
    upsert_both(vector_store, [1.0, 0.0])
    hits = vector_store.hybrid_search(
        query_text=SECRET, query_vector=[1.0, 0.0], workspace_ids=[B], k=10
    )
    assert hits and {h.metadata["workspace_id"] for h in hits} == {B}
    assert all("Sharma" not in h.content for h in hits)


# ── 3. repository ────────────────────────────────────────────────────────────


def test_repository_b_cannot_read_a_document_of_a(repo: Repository) -> None:
    doc_a, doc_b = seed(repo, FakeVectorStore(), FakeBlobStore(), vector=[1.0])
    assert repo.get_document(B, doc_a.id) is None
    assert [d.id for d in repo.list_documents(B)] == [doc_b.id]
    assert repo.delete_document(B, doc_a.id) is False
    assert repo.get_document(A, doc_a.id) == doc_a


# ── 4. deleting a workspace ──────────────────────────────────────────────────


def test_deleting_a_workspace_removes_everything_of_it_but_the_audit(repo: Repository) -> None:
    store, blobs = FakeVectorStore(), FakeBlobStore()
    doc_a, doc_b = seed(repo, store, blobs, vector=[1.0])
    user = User(email="a@example.com", password_hash="h")
    repo.create_user(user)
    repo.add_member(Membership(user_id=user.id, workspace_id=A))
    repo.append_audit(AuditEvent(workspace_id=A, action="ingest", resource_id=doc_a.id))

    purged = purge_workspace(A, repo=repo, store=store, blobs=blobs)

    assert (purged.documents, purged.blobs) == (1, 1)
    assert store.count(A) == 0 and doc_a.blob_path not in blobs.paths
    assert repo.get_workspace(A) is None and repo.get_document(A, doc_a.id) is None
    assert repo.memberships_for(user.id) == []
    assert [e.resource_id for e in repo.list_audit(A)] == [doc_a.id]
    # B is untouched.
    assert store.count(B) == 2 and doc_b.blob_path in blobs.paths
    assert repo.get_document(B, doc_b.id) == doc_b


def test_the_public_corpus_cannot_be_purged(repo: Repository) -> None:
    with pytest.raises(ValueError, match="public"):
        purge_workspace("public", repo=repo, store=FakeVectorStore(), blobs=FakeBlobStore())


# ── Pinecone (integration) ───────────────────────────────────────────────────

needs_pinecone = pytest.mark.skipif(
    settings.pinecone_api_key is None, reason="PINECONE_API_KEY not set"
)
POLL_SECONDS, POLL_TIMEOUT = 2.0, 90.0


def wait_until(condition: Callable[[], bool], what: str) -> None:
    """Pinecone is eventually consistent: poll instead of asserting at once."""
    deadline = time.monotonic() + POLL_TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(POLL_SECONDS)


@pytest.fixture(scope="module")
def pinecone_store() -> Iterator["PineconeStore"]:
    from taxlens.llm.embeddings import embed_query
    from taxlens.retrieval.pinecone_store import PineconeStore

    old_prefix = settings.pinecone_namespace_prefix
    settings.pinecone_namespace_prefix = f"test-{uuid4().hex[:8]}-"
    store = PineconeStore.from_settings()
    try:
        upsert_both(store, embed_query(SECRET))
        wait_until(lambda: store.count(A) == 2 and store.count(B) == 2, "upserts never visible")
        yield store
    finally:
        for ws in (A, B):
            store.delete_namespace(ws)
        settings.pinecone_namespace_prefix = old_prefix


@pytest.mark.integration
@needs_pinecone
def test_pinecone_a_search_for_b_never_returns_a(pinecone_store: "PineconeStore") -> None:
    from taxlens.llm.embeddings import embed_query

    hits = pinecone_store.hybrid_search(
        query_text=SECRET, query_vector=embed_query(SECRET), workspace_ids=[B], k=10
    )
    assert hits and {h.metadata["workspace_id"] for h in hits} == {B}
    assert all("Sharma" not in h.content for h in hits)


@pytest.mark.integration
@needs_pinecone
def test_pinecone_deleting_a_workspace_empties_its_namespace_only(
    pinecone_store: "PineconeStore",
) -> None:
    pinecone_store.delete_namespace(A)
    wait_until(lambda: pinecone_store.count(A) == 0, "the namespace was never emptied")
    assert pinecone_store.count(B) == 2
