"""No PII from a client document in any span the worker exports, or in any stored chunk.

The worker runs the ingestion pipeline under the real OpenInference instrumentation (LlamaIndex
traces the chunking), with spans exported to memory. The document is the synthetic Form 16A,
full of personal data. Client text is masked before it is chunked, so neither the spans nor the
vector store may hold any original. The last test checks the check: with masking switched off,
the same scan must find the PAN.

No marker on purpose: nothing external is needed, so this runs in CI on every pull request.
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from taxlens.ingestion import pipeline
from taxlens.observability import tracing
from taxlens.storage.models import Document, Workspace
from taxlens.storage.sqlite_repo import SqliteRepository
from taxlens.worker.indexer import Indexer
from tests.fakes import FakeBlobStore, FakeIngestQueue, FakeVectorStore
from tests.fixtures.make_fixtures import TDS_EMAIL, TDS_NAME, TDS_PAN, TDS_PHONE
from tests.integration.test_trace_leak import _everything

PDF = (Path(__file__).resolve().parents[1] / "fixtures" / "sample_tds_certificate.pdf").read_bytes()
ORIGINALS = [TDS_PAN, TDS_NAME, TDS_PHONE, TDS_EMAIL, "Anil Verma"]


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    import phoenix.otel

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(phoenix.otel, "register", lambda **_: provider)
    assert tracing.setup_tracing("taxlens-worker", endpoint="http://phoenix.test/v1/traces")
    yield memory
    tracing.reset_tracing()


@pytest.fixture(autouse=True)
def stub_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])


def run_worker(tmp_path: Path) -> FakeVectorStore:
    repo = SqliteRepository(tmp_path / "leak.db", migrate=True)
    repo.create_workspace(Workspace(id="ws-a", name="A"))
    blobs, queue, store = FakeBlobStore(), FakeIngestQueue(), FakeVectorStore()
    doc = Document.new(
        workspace_id="ws-a",
        sha256=hashlib.sha256(PDF).hexdigest(),
        blob_path="workspaces/ws-a/form16a.pdf",
        doc_type="client_doc",
        title=f"Form 16A, {TDS_NAME} ({TDS_PAN})",
    )
    repo.create_document(doc)
    blobs.upload(doc.blob_path, PDF)
    queue.enqueue({"workspace_id": "ws-a", "document_id": doc.id})
    Indexer(repo, store, blobs, queue).process_batch()
    stored = repo.get_document("ws-a", doc.id)
    repo.dispose()
    assert stored is not None and stored.status == "indexed", stored
    return store


def leaks(text: str) -> list[str]:
    return [value for value in ORIGINALS if value in text]


def test_no_original_in_any_span_or_chunk(exporter: InMemorySpanExporter, tmp_path: Path) -> None:
    store = run_worker(tmp_path)

    spans = exporter.get_finished_spans()
    traced = "\n".join(_everything(s) for s in spans)
    assert "ingest" in {s.name for s in spans}
    assert leaks(traced) == []
    chunks = list(store.by_workspace["ws-a"].values())
    stored = "\n".join(f"{c.content}\n{c.title}\n{c.heading}" for c in chunks)
    assert leaks(stored) == []
    # The scan proves nothing unless the masked text itself was traced and stored.
    assert "<IN_PAN_1>" in traced and "<IN_PAN_1>" in stored


def test_without_masking_the_scan_finds_the_leak(
    exporter: InMemorySpanExporter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "must_mask", lambda doc: False)
    store = run_worker(tmp_path)

    traced = "\n".join(_everything(s) for s in exporter.get_finished_spans())
    stored = "\n".join(c.content for c in store.by_workspace["ws-a"].values())
    assert TDS_PAN in traced and TDS_PAN in stored
