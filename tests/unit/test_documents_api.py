"""DELETE /documents/{id}: chunks, blob and repository item go; nothing of anyone else does."""

import hashlib
from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.retrieval.base import ChunkRecord, chunk_id
from taxlens.security.auth import create_access_token
from taxlens.storage.models import Document, User, Workspace
from taxlens.storage.purge import purge_document
from taxlens.storage.sqlite_repo import SqliteRepository
from tests.fakes import FakeBlobStore, FakeVectorStore

WS_A = {"X-Workspace-Id": "ws-a"}


def add_document(
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    workspace_id: str,
    name: str,
    chunks: int = 3,
) -> Document:
    if repo.get_workspace(workspace_id) is None:
        repo.create_workspace(Workspace(id=workspace_id, name=workspace_id))
    doc = Document.new(
        workspace_id=workspace_id,
        sha256=hashlib.sha256(f"{workspace_id}/{name}".encode()).hexdigest(),
        blob_path=f"workspaces/{workspace_id}/{name}.pdf",
        doc_type="client_doc",
    )
    repo.create_document(doc)
    blobs.upload(doc.blob_path, b"%PDF-")
    store.upsert(
        [
            ChunkRecord(
                id=chunk_id(doc.id, n),
                workspace_id=workspace_id,
                document_id=doc.id,
                content=f"{name} part {n}",
                embedding=[1.0, 0.0],
                doc_type="client_doc",
            )
            for n in range(chunks)
        ]
    )
    return doc


def chunk_ids(store: FakeVectorStore, workspace_id: str) -> set[str]:
    return set(store.by_workspace.get(workspace_id, {}))


@pytest.fixture
def client(api_app: FastAPI, auth_headers: dict[str, str]) -> TestClient:
    return TestClient(api_app, headers=auth_headers)


def test_delete_removes_chunks_blob_and_item(
    client: TestClient,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
    api_user: User,
) -> None:
    doc = add_document(api_repo, api_store, api_blobs, "ws-a", "form16")
    other = add_document(api_repo, api_store, api_blobs, "ws-a", "pan-card")

    r = client.delete(f"/documents/{doc.id}", headers=WS_A)

    assert r.status_code == 204 and r.content == b""
    assert api_repo.get_document("ws-a", doc.id) is None
    assert not any(i.startswith(f"{doc.id}#") for i in chunk_ids(api_store, "ws-a"))
    assert doc.blob_path not in api_blobs.paths
    # Only that document went.
    assert api_repo.get_document("ws-a", other.id) == other
    assert len(chunk_ids(api_store, "ws-a")) == 3 and other.blob_path in api_blobs.paths
    [row] = api_repo.list_audit("ws-a")
    assert (row.action, row.outcome, row.resource_id, row.user_id) == (
        "delete_document",
        "ok",
        doc.id,
        api_user.id,
    )


def test_a_second_delete_is_a_404_and_audited(
    client: TestClient,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
) -> None:
    doc = add_document(api_repo, api_store, api_blobs, "ws-a", "form16")
    assert client.delete(f"/documents/{doc.id}", headers=WS_A).status_code == 204
    r = client.delete(f"/documents/{doc.id}", headers=WS_A)
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert [e.outcome for e in api_repo.list_audit("ws-a")] == ["not_found", "ok"]


def test_another_workspaces_document_is_a_404_and_untouched(
    client: TestClient,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
) -> None:
    theirs = add_document(api_repo, api_store, api_blobs, "ws-b", "secret")
    r = client.delete(f"/documents/{theirs.id}", headers=WS_A)  # asked inside my own workspace
    assert r.status_code == 404
    assert api_repo.get_document("ws-b", theirs.id) == theirs
    assert len(chunk_ids(api_store, "ws-b")) == 3 and theirs.blob_path in api_blobs.paths


def test_naming_another_workspace_is_a_403_and_deletes_nothing(
    client: TestClient,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
) -> None:
    theirs = add_document(api_repo, api_store, api_blobs, "ws-b", "secret")
    r = client.delete(f"/documents/{theirs.id}", headers={"X-Workspace-Id": "ws-b"})
    assert r.status_code == 403
    assert api_repo.get_document("ws-b", theirs.id) == theirs
    assert len(chunk_ids(api_store, "ws-b")) == 3
    [row] = api_repo.list_audit("ws-b")  # filed in B's own history
    assert (row.action, row.outcome) == ("delete_document", "refused")


def test_the_workspace_header_is_required(client: TestClient) -> None:
    assert client.delete("/documents/x").status_code == 422


def test_without_the_ingest_scope_it_is_a_403(
    api_app: FastAPI,
    api_repo: SqliteRepository,
    api_store: FakeVectorStore,
    api_blobs: FakeBlobStore,
    make_user: Callable[..., User],
) -> None:
    doc = add_document(api_repo, api_store, api_blobs, "ws-a", "form16")
    reader = make_user(email="reader@example.com", scopes=["ask"], workspaces=("ws-a",))
    token = create_access_token(reader.id, ["ask"], ["ws-a"])
    r = TestClient(api_app).delete(
        f"/documents/{doc.id}", headers={"Authorization": f"Bearer {token}", **WS_A}
    )
    assert r.status_code == 403
    assert api_repo.get_document("ws-a", doc.id) == doc


def test_a_failed_chunk_delete_keeps_the_item_so_it_can_be_retried(
    api_repo: SqliteRepository, api_store: FakeVectorStore, api_blobs: FakeBlobStore
) -> None:
    doc = add_document(api_repo, api_store, api_blobs, "ws-a", "form16")

    class Down(FakeVectorStore):
        def delete_document(self, *, document_id: str, workspace_id: str) -> int:
            raise ConnectionError("vector store unreachable")

    with pytest.raises(ConnectionError):
        purge_document(doc, repo=api_repo, store=Down(), blobs=api_blobs)
    assert api_repo.get_document("ws-a", doc.id) == doc and doc.blob_path in api_blobs.paths
