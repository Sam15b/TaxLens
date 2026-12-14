"""The ingest worker with fakes: queue, blobs and store in memory, SQLite, stub embeddings."""

import base64
import hashlib
import json
import threading
from pathlib import Path

import pytest

from taxlens.ingestion import pipeline
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, Document, Workspace
from taxlens.storage.queue import QueueMessage
from taxlens.storage.sqlite_repo import SqliteRepository
from taxlens.worker import indexer as worker
from taxlens.worker.indexer import BadMessage, Indexer, blob_name_from_url, parse_message
from tests.fakes import FakeBlobStore, FakeIngestQueue, FakeVectorStore
from tests.fixtures.make_fixtures import TDS_EMAIL, TDS_NAME, TDS_PAN, TDS_PHONE

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TDS_PDF = (FIXTURES / "sample_tds_certificate.pdf").read_bytes()
ACT_PDF = (FIXTURES / "sample_act.pdf").read_bytes()
ENCRYPTED_PDF = (FIXTURES / "sample_encrypted.pdf").read_bytes()
ACT = {"id": "sample-act", "title": "Sample Act", "doc_type": "act", "act": "Sample Act, 2025"}


@pytest.fixture(autouse=True)
def stub_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])


@pytest.fixture
def repo(tmp_path: Path) -> SqliteRepository:
    r = SqliteRepository(tmp_path / "w.db", migrate=True)
    r.create_workspace(Workspace(id="ws-a", name="A"))
    return r


@pytest.fixture
def store() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def blobs() -> FakeBlobStore:
    return FakeBlobStore()


@pytest.fixture
def queue() -> FakeIngestQueue:
    return FakeIngestQueue()


@pytest.fixture
def indexer(
    repo: SqliteRepository, store: FakeVectorStore, blobs: FakeBlobStore, queue: FakeIngestQueue
) -> Indexer:
    return Indexer(repo, store, blobs, queue, visibility_timeout=60)


def upload(
    repo: SqliteRepository,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    data: bytes = TDS_PDF,
    *,
    title: str | None = None,
    doc_type: str = "client_doc",
) -> Document:
    """What POST /ingest does."""
    doc = Document.new(
        workspace_id="ws-a",
        sha256=hashlib.sha256(data).hexdigest(),
        blob_path="",
        doc_type=doc_type,  # type: ignore[arg-type]
        title=title,
    )
    doc.blob_path = f"workspaces/ws-a/{doc.id}.pdf"
    blobs.upload(doc.blob_path, data)
    repo.create_document(doc)
    queue.enqueue({"workspace_id": "ws-a", "document_id": doc.id})
    return doc


def event_grid(url: str) -> str:
    event = {
        "eventType": "Microsoft.Storage.BlobCreated",
        "subject": "/blobServices/default/containers/documents/blobs/public/sample-act.pdf",
        "data": {"api": "PutBlob", "url": url},
    }
    return base64.b64encode(json.dumps(event).encode()).decode()


# ── messages ──────────────────────────────────────────────────────────────────


def test_both_message_shapes_parse() -> None:
    assert parse_message('{"workspace_id": "w", "document_id": "d"}') == {
        "workspace_id": "w",
        "document_id": "d",
    }
    url = "https://st.blob.core.windows.net/documents/public/sample-act.pdf"
    assert parse_message(event_grid(url))["data"]["url"] == url


@pytest.mark.parametrize("raw", ["not json at all!", base64.b64encode(b"nope").decode(), "[1, 2]"])
def test_unreadable_messages_are_bad(raw: str) -> None:
    with pytest.raises(BadMessage):
        parse_message(raw)


@pytest.mark.parametrize(
    ("url", "name"),
    [
        ("https://st.blob.core.windows.net/documents/public/ita-1961.pdf", "public/ita-1961.pdf"),
        ("http://azurite:10000/devstoreaccount1/documents/public/a%20b.pdf", "public/a b.pdf"),
    ],
)
def test_blob_names_come_from_azure_and_azurite_urls(url: str, name: str) -> None:
    assert blob_name_from_url(url, "documents") == name


def test_a_blob_in_another_container_is_bad() -> None:
    with pytest.raises(BadMessage):
        blob_name_from_url("https://st.blob.core.windows.net/other/public/x.pdf", "documents")


# ── jobs ──────────────────────────────────────────────────────────────────────


def test_a_queued_client_document_is_indexed_masked_and_the_message_deleted(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
) -> None:
    doc = upload(repo, blobs, queue, title=f"Form 16A of {TDS_NAME}")

    assert indexer.process_next() == 1

    stored = repo.get_document("ws-a", doc.id)
    assert stored is not None and stored.status == "indexed" and stored.error is None
    assert stored.chunk_count > 0 and stored.pii_entities_masked >= 4
    assert queue.messages == {} and queue.poison == []
    chunks = list(store.by_workspace["ws-a"].values())
    everything = "\n".join(f"{c.content}\n{c.title}\n{c.heading}" for c in chunks)
    for original in (TDS_PAN, TDS_NAME, TDS_PHONE, TDS_EMAIL):
        assert original not in everything
    assert "<IN_PAN_1>" in everything and "<PERSON_1>" in everything
    assert all(c.title == "Form 16A of <PERSON_1>" for c in chunks)  # the same placeholder
    assert "Fees for professional services" in everything  # the rest is untouched
    assert all(not p.exists() for p in blobs.temp_files)  # the downloaded copy is gone


def test_any_document_in_a_client_workspace_is_masked(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
) -> None:
    upload(repo, blobs, queue, doc_type="circular")  # labelled public, still a client upload
    indexer.process_next()
    assert TDS_PAN not in "\n".join(c.content for c in store.by_workspace["ws-a"].values())


def test_a_corrupted_pdf_is_poisoned_after_five_attempts(
    indexer: Indexer, repo: SqliteRepository, blobs: FakeBlobStore, queue: FakeIngestQueue
) -> None:
    doc = upload(repo, blobs, queue, b"%PDF-1.7 this is not really a PDF")

    for attempt in range(1, 6):
        indexer.process_next()
        assert queue.poison == [], f"poisoned after only {attempt} attempts"
        stored = repo.get_document("ws-a", doc.id)
        assert stored is not None and stored.status == "failed" and stored.error
        queue.expire()  # the visibility timeout runs out
    indexer.process_next()  # the sixth delivery: dequeue_count 6 > 5

    assert queue.messages == {}
    assert [json.loads(p) for p in queue.poison] == [
        {"workspace_id": "ws-a", "document_id": doc.id}
    ]
    stored = repo.get_document("ws-a", doc.id)
    assert stored is not None and stored.status == "failed"
    assert stored.error is not None and stored.error.startswith("gave up after 5 attempts: ")


@pytest.mark.parametrize(
    ("data", "reason"),
    [(ENCRYPTED_PDF, "password-protected"), (ACT_PDF, "has 2 pages; the limit is 1")],
)
def test_a_pdf_no_retry_can_read_fails_at_once(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    reason: str,
) -> None:
    monkeypatch.setattr(worker.settings, "max_pdf_pages", 1)
    doc = upload(repo, blobs, queue, data)

    indexer.process_next()

    stored = repo.get_document("ws-a", doc.id)
    assert stored is not None and stored.status == "failed"
    assert stored.error is not None and reason in stored.error
    assert queue.messages == {} and queue.poison == []  # nothing to retry or to look at
    assert store.count("ws-a") == 0
    assert all(not p.exists() for p in blobs.temp_files)


def test_a_message_that_cannot_be_read_is_poisoned_at_once(
    indexer: Indexer, queue: FakeIngestQueue
) -> None:
    queue.put("garbage")
    queue.enqueue({"document_id": 7})
    assert indexer.drain() == 2
    assert queue.messages == {} and queue.poison == ["garbage", '{"document_id":7}']


def test_a_document_deleted_before_indexing_is_skipped(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
) -> None:
    doc = upload(repo, blobs, queue)
    repo.delete_document("ws-a", doc.id)
    indexer.process_next()
    assert queue.messages == {} and queue.poison == [] and store.count("ws-a") == 0


def test_a_document_deleted_while_it_is_indexed_gets_no_chunks(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = upload(repo, blobs, queue)

    def embed_then_delete(texts: list[str]) -> list[list[float]]:
        repo.delete_document("ws-a", doc.id)  # DELETE /documents/{id} meanwhile
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(pipeline, "embed_texts", embed_then_delete)
    indexer.process_next()

    assert store.count("ws-a") == 0
    assert queue.messages == {} and queue.poison == []


def test_a_document_deleted_during_the_upsert_has_its_chunks_removed(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = upload(repo, blobs, queue)
    upsert = store.upsert

    def upsert_then_delete(chunks: object) -> None:
        upsert(chunks)  # type: ignore[arg-type]
        repo.delete_document("ws-a", doc.id)

    monkeypatch.setattr(store, "upsert", upsert_then_delete)
    indexer.process_next()

    assert store.count("ws-a") == 0


def test_an_indexed_document_is_not_indexed_again(
    indexer: Indexer, repo: SqliteRepository, blobs: FakeBlobStore, queue: FakeIngestQueue
) -> None:
    doc = upload(repo, blobs, queue)
    indexer.process_next()
    queue.enqueue({"workspace_id": "ws-a", "document_id": doc.id})  # a duplicate delivery
    blobs.blobs.clear()  # would fail if it downloaded again

    indexer.process_next()

    assert queue.messages == {} and queue.poison == []


def test_a_bulk_loaded_public_blob_is_registered_and_indexed_unmasked(
    indexer: Indexer,
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "load_sources", lambda: {"sample-act": ACT})
    blobs.upload("public/sample-act.pdf", ACT_PDF)
    queue.put(event_grid("http://azurite:10000/devstoreaccount1/documents/public/sample-act.pdf"))

    indexer.process_next()

    [doc] = repo.list_documents(PUBLIC_WORKSPACE_ID)
    assert (doc.status, doc.doc_type, doc.title) == ("indexed", "act", "Sample Act")
    assert doc.blob_path == "public/sample-act.pdf" and doc.pii_entities_masked == 0
    chunks = list(store.by_workspace[PUBLIC_WORKSPACE_ID].values())
    assert {c.act for c in chunks} == {"Sample Act, 2025"}  # the sources.yaml metadata
    assert queue.messages == {}


def test_a_public_blob_outside_sources_yaml_is_poisoned(
    indexer: Indexer,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "load_sources", lambda: {})
    blobs.upload("public/unknown.pdf", ACT_PDF)
    queue.put(event_grid("https://st.blob.core.windows.net/documents/public/unknown.pdf"))
    indexer.process_next()
    assert len(queue.poison) == 1


def test_drain_stops_when_only_failing_messages_are_left(
    indexer: Indexer, repo: SqliteRepository, blobs: FakeBlobStore, queue: FakeIngestQueue
) -> None:
    upload(repo, blobs, queue)
    upload(repo, blobs, queue, b"%PDF-broken")
    assert indexer.drain() == 2
    assert len(queue.messages) == 1  # the broken one, hidden until its timeout


def test_main_once_drains_the_queue(monkeypatch: pytest.MonkeyPatch, indexer: Indexer) -> None:
    calls: list[str] = []
    monkeypatch.setattr(worker.Indexer, "from_settings", classmethod(lambda cls: indexer))
    monkeypatch.setattr(indexer, "drain", lambda: calls.append("drain") or 0)
    monkeypatch.setattr(worker.settings, "db_backend", "cosmos")  # no migration in the test
    assert worker.main(["--once"]) == 0
    assert calls == ["drain"]


def test_a_transient_error_leaves_the_message_for_a_retry(
    indexer: Indexer,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "load_sources", lambda: {"sample-act": ACT})
    queue.put(event_grid("https://st.blob.core.windows.net/documents/public/sample-act.pdf"))
    # The blob isn't there (yet): the download fails, which a later attempt can fix.
    indexer.process_next()
    assert len(queue.messages) == 1 and queue.poison == []


def test_a_message_is_renewed_while_its_document_is_indexed(
    repo: SqliteRepository,
    store: FakeVectorStore,
    blobs: FakeBlobStore,
    queue: FakeIngestQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Found on day 24: the 1961 Act outlasts the timeout, and a second execution got it too."""
    doc = upload(repo, blobs, queue)
    renewed = threading.Event()

    def slow(texts: list[str]) -> list[list[float]]:
        assert renewed.wait(5), "the message was not renewed during the work"
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(pipeline, "embed_texts", slow)
    renew = queue.renew

    def spy(msg: QueueMessage, visibility_timeout: int) -> QueueMessage:
        out = renew(msg, visibility_timeout)
        renewed.set()
        return out

    monkeypatch.setattr(queue, "renew", spy)
    Indexer(repo, store, blobs, queue, visibility_timeout=0.03).process_next()  # type: ignore[arg-type]

    stored = repo.get_document("ws-a", doc.id)
    assert stored is not None and stored.status == "indexed"
    assert queue.messages == {}  # deleted with the renewed receipt: the fake rejects a stale one


def test_a_failed_renewal_does_not_stop_the_job(
    indexer: Indexer, queue: FakeIngestQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue.put("{}")
    [msg] = queue.receive(1, 60)
    tried = threading.Event()

    def down(msg: QueueMessage, visibility_timeout: int) -> QueueMessage:
        tried.set()
        raise ConnectionError("queue unreachable")

    monkeypatch.setattr(queue, "renew", down)
    with worker._Lease(queue, msg, 0.03) as lease:  # type: ignore[arg-type]
        assert tried.wait(5)
    assert lease.msg is msg and not lease._thread.is_alive()


def test_only_one_message_is_taken_at_a_time(
    indexer: Indexer, repo: SqliteRepository, blobs: FakeBlobStore, queue: FakeIngestQueue
) -> None:
    upload(repo, blobs, queue)
    upload(repo, blobs, queue, ACT_PDF)
    assert indexer.process_next() == 1
    [waiting] = queue.messages.values()
    assert waiting[1:3] == [0, True]  # never received: free for another execution


def test_the_loop_survives_a_queue_outage(
    indexer: Indexer, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = worker._Stop()
    calls: list[int] = []

    def receive(max_messages: int, visibility_timeout: int) -> list[object]:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("queue unreachable")
        stop.requested = True
        return []

    monkeypatch.setattr(indexer.queue, "receive", receive)
    monkeypatch.setattr(stop, "wait", lambda seconds: None)
    indexer.run_forever(stop)
    assert len(calls) == 2
