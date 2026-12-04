"""AzureBlobStore against Azurite, in a throwaway container.

    docker compose up -d azurite        # or: npx azurite --location var/azurite
    uv run pytest -m integration tests/integration/test_blob_store.py -q

Skipped when Azurite isn't listening on 127.0.0.1:10000.
"""

import socket
from collections.abc import Iterator
from uuid import uuid4

import pytest

from taxlens.config import settings
from taxlens.storage import blob as blob_module
from taxlens.storage.blob import AzureBlobStore

AZURITE = "UseDevelopmentStorage=true"  # Azurite's well-known account on 127.0.0.1


def azurite_running(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not azurite_running(10000), reason="Azurite is not running"),
]


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[AzureBlobStore]:
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "azure_storage_connection_string", SecretStr(AZURITE))
    monkeypatch.setattr(settings, "blob_container", f"test-{uuid4().hex[:12]}")
    blob_module.get_blob_store.cache_clear()
    store = blob_module.get_blob_store()
    assert isinstance(store, AzureBlobStore)
    yield store
    store.container.delete_container()
    blob_module.get_blob_store.cache_clear()


def test_the_container_is_created_when_missing(store: AzureBlobStore) -> None:
    assert store.container.exists()


def test_upload_download_delete_round_trip(store: AzureBlobStore) -> None:
    path = "workspaces/ws-a/doc-1.pdf"
    store.upload(path, b"%PDF-1.7 first")
    store.upload(path, b"%PDF-1.7 second")  # overwrites

    with store.download_to_temp(path) as local:
        assert local.read_bytes() == b"%PDF-1.7 second"
        assert local.suffix == ".pdf"
    assert not local.exists()  # the temporary copy is gone afterwards

    assert store.delete(path) is True
    assert store.delete(path) is False
    assert not store.exists(path)


def test_the_temporary_copy_is_removed_on_error(store: AzureBlobStore) -> None:
    store.upload("a.pdf", b"%PDF-")
    with pytest.raises(RuntimeError), store.download_to_temp("a.pdf") as local:
        raise RuntimeError("ingest failed")
    assert not local.exists()
