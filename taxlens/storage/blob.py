"""Blob upload/download: Azurite connection string locally, managed identity in Azure.

Only deletion exists so far, behind the ``BlobStore`` protocol, so ``DELETE /documents/{id}`` can
already call it. The Azure-backed store, upload and download arrive with ``POST /ingest`` on day 17
(see docs/08-deployment-cicd.md). Until then ``get_blob_store()`` returns ``PendingBlobStore``,
which deletes nothing and says so in the log.
"""

import logging
from functools import lru_cache
from typing import Protocol

log = logging.getLogger(__name__)


class BlobStore(Protocol):
    def delete(self, path: str) -> bool:
        """Delete the blob at ``path``; returns False if there was none."""
        ...


class PendingBlobStore:
    """Stand-in until blob storage is built (day 17): there are no uploaded blobs yet."""

    def delete(self, path: str) -> bool:
        log.warning("blob storage is not built yet (day 17): nothing deleted")
        return False


@lru_cache
def get_blob_store() -> BlobStore:
    return PendingBlobStore()
