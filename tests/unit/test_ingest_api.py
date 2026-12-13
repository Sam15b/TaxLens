"""POST /ingest and GET /documents/{id} (docs/05-api-reference.md § 5.3)."""

import hashlib
import json
from collections.abc import Callable, Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.config import settings
from taxlens.security.auth import create_access_token
from taxlens.storage.models import Document, User, document_id_for
from taxlens.storage.sqlite_repo import SqliteRepository
from tests.fakes import FakeBlobStore, FakeIngestQueue

WS_A = {"X-Workspace-Id": "ws-a"}
PDF = b"%PDF-1.7\n1 0 obj << >> endobj\ntrailer << >>\n%%EOF\n"


@pytest.fixture
def client(api_app: FastAPI, auth_headers: dict[str, str]) -> TestClient:
    return TestClient(api_app, headers=auth_headers)


def upload(
    client: TestClient,
    data: bytes = PDF,
    *,
    name: str = "form16.pdf",
    headers: dict[str, str] | None = None,
    **form: str,
) -> object:
    return client.post(
        "/ingest",
        files={"file": (name, data, "application/pdf")},
        data=form,
        headers=WS_A if headers is None else headers,
    )


def test_an_upload_is_stored_recorded_and_queued(
    client: TestClient,
    api_repo: SqliteRepository,
    api_blobs: FakeBlobStore,
    api_queue: FakeIngestQueue,
) -> None:
    r = upload(client, title="AY 2024-25 intimation")

    assert r.status_code == 202
    body = r.json()
    doc_id = document_id_for("ws-a", hashlib.sha256(PDF).hexdigest())
    assert body == {"document_id": doc_id, "status": "queued", "duplicate": False}
    doc = api_repo.get_document("ws-a", doc_id)
    assert doc is not None
    assert (doc.status, doc.doc_type, doc.title) == (
        "queued",
        "client_doc",
        "AY 2024-25 intimation",
    )
    assert doc.blob_path == f"workspaces/ws-a/{doc_id}.pdf"
    assert api_blobs.blobs[doc.blob_path] == PDF
    assert [json.loads(c) for c in api_queue.contents] == [
        {"workspace_id": "ws-a", "document_id": doc_id}
    ]


def test_the_same_file_again_is_a_duplicate(client: TestClient, api_queue: FakeIngestQueue) -> None:
    first = upload(client).json()
    again = upload(client, name="renamed.pdf", doc_type="notification")

    assert again.status_code == 202
    assert again.json() == {**first, "duplicate": True}
    assert len(api_queue.contents) == 1  # nothing queued twice


def test_the_same_file_in_another_workspace_is_a_new_document(
    client: TestClient, make_user: Callable[..., User], api_app: FastAPI
) -> None:
    other = make_user(email="b@example.com", scopes=["ingest"], workspaces=("ws-b",))
    token = create_access_token(other.id, other.scopes, ["ws-b"])
    theirs = TestClient(api_app, headers={"Authorization": f"Bearer {token}"})

    a = upload(client).json()
    b = upload(theirs, headers={"X-Workspace-Id": "ws-b"}).json()

    assert a["document_id"] != b["document_id"] and b["duplicate"] is False


def test_a_failed_document_is_queued_again(
    client: TestClient, api_repo: SqliteRepository, api_queue: FakeIngestQueue
) -> None:
    doc_id = upload(client).json()["document_id"]
    api_repo.update_document("ws-a", doc_id, status="failed", error="boom")
    api_queue.messages.clear()

    r = upload(client)

    assert r.json() == {"document_id": doc_id, "status": "queued", "duplicate": True}
    doc = api_repo.get_document("ws-a", doc_id)
    assert doc is not None and (doc.status, doc.error) == ("queued", None)
    assert len(api_queue.contents) == 1


def test_a_file_over_the_limit_is_413(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, api_queue: FakeIngestQueue
) -> None:
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    r = upload(client, PDF + b"0" * (1024 * 1024))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"
    assert api_queue.contents == []


@pytest.mark.parametrize(
    "data",
    [b"PK\x03\x04 a zip renamed to .pdf", b"<html>%PDF-</html>", b"\xef\xbb\xbf%PDF-1.7"],
)
def test_anything_but_a_pdf_is_415(
    client: TestClient, api_blobs: FakeBlobStore, data: bytes
) -> None:
    r = upload(client, data, name="looks-like.pdf")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"
    assert api_blobs.blobs == {}


def test_a_huge_upload_is_refused_before_it_is_read_or_authenticated(
    api_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI parses the body before the auth dependencies run, so the limit can't wait."""
    monkeypatch.setattr(settings, "max_upload_mb", 1)

    def chunks() -> Iterator[bytes]:  # chunked: no Content-Length to go by
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n'
        for _ in range(50):
            yield b"0" * (1024 * 1024)

    form = {"Content-Type": "multipart/form-data; boundary=b", "X-Request-Id": "big"}
    client = TestClient(api_app)
    streamed = client.post("/ingest", content=chunks(), headers=form)
    declared = client.post("/ingest", content=b"0" * (3 * 1024 * 1024), headers=form)

    for r in (streamed, declared):
        assert r.status_code == 413
        assert r.json()["error"] == {
            "code": "payload_too_large",
            "message": "Request body too large",
            "request_id": "big",
        }


@pytest.mark.parametrize("name", ["../../public/ita-2025.pdf", "C:\\temp\\x.pdf", "a\u202efdp.exe"])
def test_the_file_name_never_reaches_a_path_or_the_repository(
    client: TestClient, api_repo: SqliteRepository, api_blobs: FakeBlobStore, name: str
) -> None:
    doc_id = upload(client, name=name).json()["document_id"]
    assert list(api_blobs.blobs) == [f"workspaces/ws-a/{doc_id}.pdf"]
    doc = api_repo.get_document("ws-a", doc_id)
    assert doc is not None and name not in doc.model_dump_json() and doc.title is None


def test_an_overlong_file_name_is_400(client: TestClient, api_blobs: FakeBlobStore) -> None:
    assert upload(client, name="a" * 251 + ".pdf").status_code == 202
    api_blobs.blobs.clear()
    r = upload(client, PDF + b"2", name="a" * 252 + ".pdf")
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_request"
    assert api_blobs.blobs == {}


def test_an_empty_file_is_400(client: TestClient) -> None:
    r = upload(client, b"")
    assert r.status_code == 400 and r.json()["error"]["code"] == "empty_file"


def test_an_unknown_doc_type_is_422(client: TestClient) -> None:
    assert upload(client, doc_type="invoice").status_code == 422


def test_a_workspace_the_caller_is_not_in_is_403(
    client: TestClient, make_user: Callable[..., User], api_blobs: FakeBlobStore
) -> None:
    make_user(email="b@example.com", workspaces=("ws-b",))
    r = upload(client, headers={"X-Workspace-Id": "ws-b"})
    assert r.status_code == 403 and api_blobs.blobs == {}


def test_the_public_corpus_takes_admin_uploads_of_public_documents_only(
    api_app: FastAPI, make_user: Callable[..., User]
) -> None:
    public = {"X-Workspace-Id": "public"}
    member = make_user(email="m@example.com", scopes=["ingest"], workspaces=("public",))
    admin = make_user(email="a@example.com", workspaces=("public",))

    def as_user(user: User) -> TestClient:
        token = create_access_token(user.id, user.scopes, ["public"])
        return TestClient(api_app, headers={"Authorization": f"Bearer {token}"})

    assert upload(as_user(member), headers=public, doc_type="circular").status_code == 403
    assert upload(as_user(admin), headers=public).status_code == 400  # client_doc
    assert upload(as_user(admin), headers=public, doc_type="circular").status_code == 202


def test_a_queue_outage_marks_the_document_failed(
    client: TestClient, api_repo: SqliteRepository, api_queue: FakeIngestQueue
) -> None:
    def down(msg: object) -> None:
        raise ConnectionError("queue unreachable")

    api_queue.enqueue = down  # type: ignore[method-assign]
    r = upload(client)

    assert r.status_code == 503 and r.json()["error"]["code"] == "queue_unavailable"
    doc_id = document_id_for("ws-a", hashlib.sha256(PDF).hexdigest())
    doc = api_repo.get_document("ws-a", doc_id)
    assert doc is not None and doc.status == "failed"  # so the next upload queues it again


def test_an_upload_is_audited_with_the_file_hash(
    client: TestClient, api_repo: SqliteRepository, api_user: User
) -> None:
    doc_id = upload(client).json()["document_id"]
    [row] = api_repo.list_audit("ws-a")
    assert (row.action, row.outcome, row.user_id) == ("ingest", "ok", api_user.id)
    assert row.resource_id == doc_id
    assert row.request_hash == hashlib.sha256(PDF).hexdigest()


def test_a_rejected_upload_is_audited_as_refused(
    client: TestClient, api_repo: SqliteRepository
) -> None:
    upload(client, b"not a pdf")
    [row] = api_repo.list_audit("ws-a")
    assert (row.action, row.outcome) == ("ingest", "refused")


# ── GET /documents/{id} ───────────────────────────────────────────────────────


def test_get_document_reports_the_indexing_status(
    client: TestClient, api_repo: SqliteRepository
) -> None:
    doc_id = upload(client).json()["document_id"]
    assert client.get(f"/documents/{doc_id}", headers=WS_A).json()["status"] == "queued"

    api_repo.update_document(
        "ws-a", doc_id, status="indexed", chunk_count=37, pii_entities_masked=12
    )
    r = client.get(f"/documents/{doc_id}", headers=WS_A)

    assert r.status_code == 200
    body = r.json()
    assert {k: body[k] for k in ("document_id", "status", "doc_type", "chunk_count")} == {
        "document_id": doc_id,
        "status": "indexed",
        "doc_type": "client_doc",
        "chunk_count": 37,
    }
    assert (body["pii_entities_masked"], body["suspicious_chunks"], body["error"]) == (12, 0, None)
    assert "title" not in body and "blob_path" not in body and "sha256" not in body


def test_another_workspaces_document_is_404(
    client: TestClient, api_repo: SqliteRepository, make_user: Callable[..., User]
) -> None:
    make_user(email="b@example.com", workspaces=("ws-b",))
    theirs = Document.new(
        workspace_id="ws-b",
        sha256="b" * 64,
        blob_path="workspaces/ws-b/x.pdf",
        doc_type="client_doc",
    )
    api_repo.create_document(theirs)

    assert client.get(f"/documents/{theirs.id}", headers=WS_A).status_code == 404
    assert client.get("/documents/missing", headers=WS_A).status_code == 404
    rows = api_repo.list_audit("ws-a")
    assert [(r.action, r.outcome) for r in rows] == [("read_document", "not_found")] * 2


def test_get_document_needs_the_ingest_scope(
    api_app: FastAPI, make_user: Callable[..., User]
) -> None:
    reader = make_user(email="r@example.com", scopes=["ask"], workspaces=("ws-a",))
    token = create_access_token(reader.id, reader.scopes, ["ws-a"])
    r = TestClient(api_app).get(
        "/documents/x", headers={"Authorization": f"Bearer {token}", **WS_A}
    )
    assert r.status_code == 403
