"""Without keys or connection strings, blob, queue and Cosmos DB all authenticate with one shared
managed-identity credential (``AZURE_CLIENT_ID``). No request is made: the clients are lazy."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import pytest

from taxlens.config import settings
from taxlens.storage.blob import AzureBlobStore, get_blob_store
from taxlens.storage.cosmos_repo import CosmosRepository
from taxlens.storage.credentials import azure_credential
from taxlens.storage.queue import AzureIngestQueue, get_ingest_queue
from tests.fakes import FakeCosmosDatabase

CLIENT_ID = "11111111-2222-3333-4444-555555555555"


class Credential:
    """Stands in for DefaultAzureCredential and records how it was built."""

    made: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        Credential.made.append(kwargs)

    def get_token(self, *scopes: str, **kwargs: Any) -> Any:
        raise AssertionError("no token is requested while building clients")


@pytest.fixture(autouse=True)
def identity_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Azure-shaped settings: account URLs and an endpoint, no key, no connection string."""
    monkeypatch.setattr("azure.identity.DefaultAzureCredential", Credential)
    monkeypatch.setattr(settings, "azure_client_id", CLIENT_ID)
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_account_url", "https://st.blob.core.windows.net")
    monkeypatch.setattr(settings, "azure_storage_queue_url", "https://st.queue.core.windows.net")
    monkeypatch.setattr(settings, "cosmos_endpoint", "https://acct.documents.azure.com:443/")
    monkeypatch.setattr(settings, "cosmos_key", None)
    Credential.made = []
    for cached in (azure_credential, get_blob_store, get_ingest_queue):
        cached.cache_clear()
    yield
    for cached in (azure_credential, get_blob_store, get_ingest_queue):
        cached.cache_clear()


def test_blob_queue_and_cosmos_share_one_managed_identity_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cosmos: dict[str, Any] = {}

    class CosmosClient:
        def __init__(self, url: str, credential: Any) -> None:
            cosmos.update(url=url, credential=credential)

        def get_database_client(self, name: str) -> Any:
            return FakeCosmosDatabase()

    monkeypatch.setattr("taxlens.storage.cosmos_repo.CosmosClient", CosmosClient)

    store = get_blob_store()
    queue = get_ingest_queue()
    CosmosRepository.from_settings()

    assert Credential.made == [{"managed_identity_client_id": CLIENT_ID}]
    shared = azure_credential()
    assert isinstance(store, AzureBlobStore)
    assert store.container.credential is shared
    assert isinstance(queue, AzureIngestQueue)
    assert queue.jobs.credential is shared and queue.poison.credential is shared
    assert cosmos == {"url": settings.cosmos_endpoint, "credential": shared}


def test_the_cosmos_emulator_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    class CosmosClient:
        def __init__(self, url: str, credential: Any) -> None:
            seen.append(credential)

        def get_database_client(self, name: str) -> Any:
            return FakeCosmosDatabase()

    monkeypatch.setattr("taxlens.storage.cosmos_repo.CosmosClient", CosmosClient)
    CosmosRepository.connect("https://localhost:8081/", "taxlens", key="emulator-key")
    assert seen == ["emulator-key"]
    assert Credential.made == []


def test_prod_without_a_client_id_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(settings, "azure_client_id", None)
    monkeypatch.setattr(settings, "app_env", "prod")
    with caplog.at_level(logging.WARNING, logger="taxlens.storage.credentials"):
        azure_credential()
    assert "AZURE_CLIENT_ID is not set" in caplog.text
    assert Credential.made == [{"managed_identity_client_id": None}]
