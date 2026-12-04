"""The upload path end to end on Azurite: POST /ingest → blob + queue → worker → indexed.

    docker compose up -d azurite        # or: npx azurite --location var/azurite
    uv run pytest -m integration tests/integration/test_ingest_azurite.py -q

Real blob and queue clients on throwaway names; the vector store is in memory and the
embeddings are stubbed, so no Pinecone key is needed.
"""

from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from taxlens.api.deps import get_blob_store, get_ingest_queue
from taxlens.config import settings
from taxlens.ingestion import pipeline
from taxlens.storage.blob import AzureBlobStore
from taxlens.storage.queue import AzureIngestQueue
from taxlens.storage.sqlite_repo import SqliteRepository
from taxlens.worker.indexer import Indexer
from tests.fakes import FakeVectorStore
from tests.fixtures.make_fixtures import TDS_PAN
from tests.integration.test_blob_store import AZURITE, azurite_running

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not azurite_running(10001), reason="Azurite is not running"),
]

PDF = (Path(__file__).resolve().parents[1] / "fixtures" / "sample_tds_certificate.pdf").read_bytes()


@pytest.fixture
def azure(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[AzureBlobStore, AzureIngestQueue]]:
    suffix = uuid4().hex[:12]
    monkeypatch.setattr(settings, "azure_storage_connection_string", SecretStr(AZURITE))
    monkeypatch.setattr(settings, "blob_container", f"docs-{suffix}")
    monkeypatch.setattr(settings, "ingest_queue", f"jobs-{suffix}")
    monkeypatch.setattr(settings, "poison_queue", f"poison-{suffix}")
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])
    blobs, queue = AzureBlobStore.from_settings(), AzureIngestQueue.from_settings()
    yield blobs, queue
    blobs.container.delete_container()
    queue.jobs.delete_queue()
    queue.poison.delete_queue()


def test_an_upload_goes_from_queued_to_indexed(
    azure: tuple[AzureBlobStore, AzureIngestQueue],
    api_app: FastAPI,
    api_repo: SqliteRepository,
    auth_headers: dict[str, str],
) -> None:
    blobs, queue = azure
    api_app.dependency_overrides[get_blob_store] = lambda: blobs
    api_app.dependency_overrides[get_ingest_queue] = lambda: queue
    client = TestClient(api_app, headers={**auth_headers, "X-Workspace-Id": "ws-a"})

    r = client.post("/ingest", files={"file": ("form16a.pdf", PDF, "application/pdf")})
    assert r.status_code == 202
    doc_id = r.json()["document_id"]
    assert blobs.exists(f"workspaces/ws-a/{doc_id}.pdf")
    assert client.get(f"/documents/{doc_id}").json()["status"] == "queued"

    store = FakeVectorStore()
    assert Indexer(api_repo, store, blobs, queue, visibility_timeout=60).drain() == 1

    body = client.get(f"/documents/{doc_id}").json()
    assert body["status"] == "indexed" and body["chunk_count"] > 0
    assert body["pii_entities_masked"] > 0
    assert TDS_PAN not in "\n".join(c.content for c in store.by_workspace["ws-a"].values())
    assert queue.jobs.get_queue_properties().approximate_message_count == 0
