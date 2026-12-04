"""Blob storage for uploaded documents: Azurite locally, managed identity in Azure.

``get_blob_store()`` picks the backend from the settings (docs/08-deployment-cicd.md § 8.2):

- ``AZURE_STORAGE_CONNECTION_STRING`` set (Azurite, or a local test account): use it, and create
  the container if it is missing. Only local setups do that; in Azure the container is provisioned.
- else ``AZURE_STORAGE_ACCOUNT_URL`` set: ``DefaultAzureCredential`` with the user-assigned
  identity ``AZURE_CLIENT_ID`` (the Container Apps identity, or your ``az login`` on a laptop).
- else: ``UnconfiguredBlobStore``. Uploads and downloads fail with a clear message; a delete has
  nothing to delete and says so, so ``DELETE /documents`` still works for local-path documents
  registered by ``scripts/seed_index.py``.

Paths are blob names inside the container: ``workspaces/{ws}/{doc_id}.pdf`` for API uploads,
``public/<source id>.pdf`` for the bulk-loaded public corpus.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from taxlens.config import settings

log = logging.getLogger(__name__)

NOT_CONFIGURED = "blob storage is not configured: set AZURE_STORAGE_CONNECTION_STRING (Azurite) "
NOT_CONFIGURED += "or AZURE_STORAGE_ACCOUNT_URL"


class BlobStore(Protocol):
    def upload(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path``, replacing what is there."""
        ...

    def download_to_temp(self, path: str) -> Any:
        """A context manager yielding a local temporary copy (a ``Path``), deleted on exit."""
        ...

    def delete(self, path: str) -> bool:
        """Delete the blob at ``path``; returns False if there was none."""
        ...


@contextmanager
def _temp_file(data: bytes, suffix: str) -> Iterator[Path]:
    """``data`` in a temporary file that is removed afterwards. Client documents hold PII, so the
    copy never outlives the work on it."""
    fd, name = tempfile.mkstemp(prefix="taxlens-", suffix=suffix)
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


class AzureBlobStore:
    """One container of an Azure Storage account (or Azurite)."""

    def __init__(self, container: Any) -> None:
        """``container`` is an ``azure.storage.blob.ContainerClient``."""
        self.container = container

    @classmethod
    def from_settings(cls) -> AzureBlobStore:
        from azure.storage.blob import BlobServiceClient

        if settings.azure_storage_connection_string is not None:
            service = BlobServiceClient.from_connection_string(
                settings.azure_storage_connection_string.get_secret_value()
            )
            container = service.get_container_client(settings.blob_container)
            if not container.exists():  # local only: Azure provisions it (docs/08 § 8.2)
                container.create_container()
            return cls(container)
        if settings.azure_storage_account_url:
            service = BlobServiceClient(settings.azure_storage_account_url, credential=credential())
            return cls(service.get_container_client(settings.blob_container))
        raise RuntimeError(NOT_CONFIGURED)

    def upload(self, path: str, data: bytes) -> None:
        self.container.upload_blob(path, data, overwrite=True)

    @contextmanager
    def download_to_temp(self, path: str) -> Iterator[Path]:
        data = self.container.download_blob(path).readall()
        with _temp_file(data, Path(path).suffix) as local:
            yield local

    def read(self, path: str) -> bytes:
        return bytes(self.container.download_blob(path).readall())

    def delete(self, path: str) -> bool:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self.container.delete_blob(path)
        except ResourceNotFoundError:
            return False
        return True

    def exists(self, path: str) -> bool:
        return bool(self.container.get_blob_client(path).exists())


class UnconfiguredBlobStore:
    """No storage account configured: there are no uploaded blobs to read or delete."""

    def upload(self, path: str, data: bytes) -> None:
        raise RuntimeError(NOT_CONFIGURED)

    @contextmanager
    def download_to_temp(self, path: str) -> Iterator[Path]:
        raise RuntimeError(NOT_CONFIGURED)
        yield Path(path)  # pragma: no cover - makes this a generator

    def delete(self, path: str) -> bool:
        log.warning("blob storage is not configured: nothing deleted")
        return False


def credential() -> Any:
    """Managed identity in Azure (``AZURE_CLIENT_ID`` picks the user-assigned one), ``az login``
    on a laptop. Shared by the blob and queue clients."""
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential(managed_identity_client_id=settings.azure_client_id)


def storage_configured() -> bool:
    return bool(settings.azure_storage_connection_string or settings.azure_storage_account_url)


@lru_cache
def get_blob_store() -> BlobStore:
    return AzureBlobStore.from_settings() if storage_configured() else UnconfiguredBlobStore()
