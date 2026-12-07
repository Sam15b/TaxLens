"""Which blob backend the settings select, and the unconfigured fallback."""

from collections.abc import Iterator

import pytest
from pydantic import SecretStr

from taxlens.config import settings
from taxlens.storage import blob
from taxlens.storage.blob import AzureBlobStore, UnconfiguredBlobStore, get_blob_store
from taxlens.storage.credentials import azure_credential


@pytest.fixture(autouse=True)
def fresh_store() -> Iterator[None]:
    get_blob_store.cache_clear()
    azure_credential.cache_clear()
    yield
    get_blob_store.cache_clear()
    azure_credential.cache_clear()


def test_without_storage_settings_uploads_fail_and_deletes_are_no_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_account_url", None)
    store = get_blob_store()
    assert isinstance(store, UnconfiguredBlobStore)
    assert store.delete("workspaces/ws-a/x.pdf") is False
    with pytest.raises(RuntimeError, match="AZURE_STORAGE_CONNECTION_STRING"):
        store.upload("x.pdf", b"%PDF-")
    with pytest.raises(RuntimeError), store.download_to_temp("x.pdf"):
        pass


def test_an_account_url_uses_the_managed_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_account_url", "https://st.blob.core.windows.net")
    monkeypatch.setattr(settings, "azure_client_id", "11111111-2222-3333-4444-555555555555")
    seen: dict[str, object] = {}

    class Credential:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

        def get_token(self, *scopes: str, **kwargs: object) -> object:  # a TokenCredential
            raise AssertionError("no request is made")

    monkeypatch.setattr("azure.identity.DefaultAzureCredential", Credential)
    store = get_blob_store()
    assert isinstance(store, AzureBlobStore)
    assert seen == {"managed_identity_client_id": "11111111-2222-3333-4444-555555555555"}
    assert store.container.container_name == settings.blob_container


def test_a_connection_string_wins_over_the_account_url(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []

    class Container:
        def exists(self) -> bool:
            return False

        def create_container(self) -> None:
            created.append("yes")

    class Service:
        @classmethod
        def from_connection_string(cls, conn: str) -> "Service":
            assert conn == "UseDevelopmentStorage=true"
            return cls()

        def get_container_client(self, name: str) -> Container:
            return Container()

    monkeypatch.setattr(
        settings, "azure_storage_connection_string", SecretStr("UseDevelopmentStorage=true")
    )
    monkeypatch.setattr(settings, "azure_storage_account_url", "https://st.blob.core.windows.net")
    monkeypatch.setattr("azure.storage.blob.BlobServiceClient", Service)
    assert isinstance(get_blob_store(), AzureBlobStore)
    assert created == ["yes"]  # local only: created when missing


def test_storage_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_account_url", None)
    assert blob.storage_configured() is False
    monkeypatch.setattr(settings, "azure_storage_account_url", "https://x")
    assert blob.storage_configured() is True
