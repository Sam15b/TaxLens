"""The ingest job queue (Azure Storage Queue, Azurite locally) and its poison queue.

The API enqueues ``{"workspace_id": ..., "document_id": ...}`` for each upload; the worker
(``taxlens/worker/indexer.py``) receives, processes and deletes, renewing the message while it
works so that no other receiver gets it. A message the worker fails on is
not deleted, so it becomes visible again after ``visibility_timeout`` and its ``dequeue_count``
goes up; past ``MAX_DEQUEUE`` the worker moves it to the poison queue with ``to_poison``.

Event Grid writes ``BlobCreated`` events for bulk-loaded public files to the same queue, Base64
encoded. Messages are therefore read as raw text (no decode policy) and the worker decodes them.
Settings work as for blobs: a connection string (Azurite, queues created if missing) or
``AZURE_STORAGE_QUEUE_URL`` with the managed identity (``azure_credential()``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Protocol

from taxlens.config import settings
from taxlens.storage.credentials import azure_credential

NOT_CONFIGURED = "the ingest queue is not configured: set AZURE_STORAGE_CONNECTION_STRING "
NOT_CONFIGURED += "(Azurite) or AZURE_STORAGE_QUEUE_URL"


@dataclass(frozen=True)
class QueueMessage:
    id: str
    pop_receipt: str = field(repr=False)
    content: str = field(repr=False)
    dequeue_count: int
    """How many times the message has been received, this time included."""


class IngestQueue(Protocol):
    def enqueue(self, msg: Mapping[str, Any]) -> None: ...

    def receive(self, max_messages: int, visibility_timeout: int) -> list[QueueMessage]:
        """Up to ``max_messages`` messages, each hidden from other receivers for
        ``visibility_timeout`` seconds unless deleted first."""
        ...

    def renew(self, msg: QueueMessage, visibility_timeout: int) -> QueueMessage:
        """Hide ``msg`` for another ``visibility_timeout`` seconds from now. Returns the message to
        use from here on: the old pop receipt stops working."""
        ...

    def delete(self, msg: QueueMessage) -> None: ...

    def to_poison(self, msg: QueueMessage) -> None:
        """Copy ``msg`` to the poison queue, then delete it from this one."""
        ...


def encode(msg: Mapping[str, Any]) -> str:
    return json.dumps(dict(msg), separators=(",", ":"), sort_keys=True)


class AzureIngestQueue:
    def __init__(self, jobs: Any, poison: Any) -> None:
        """``jobs`` and ``poison`` are ``azure.storage.queue.QueueClient`` objects."""
        self.jobs = jobs
        self.poison = poison

    @classmethod
    def from_settings(cls) -> AzureIngestQueue:
        from azure.core.exceptions import ResourceExistsError
        from azure.storage.queue import QueueClient

        names = (settings.ingest_queue, settings.poison_queue)
        if settings.azure_storage_connection_string is not None:
            conn = settings.azure_storage_connection_string.get_secret_value()
            jobs, poison = (QueueClient.from_connection_string(conn, n) for n in names)
            for q in (jobs, poison):  # local only: Azure provisions them (docs/08 § 8.2)
                try:
                    q.create_queue()
                except ResourceExistsError:
                    pass
            return cls(jobs, poison)
        if settings.azure_storage_queue_url:
            url, cred = settings.azure_storage_queue_url, azure_credential()
            return cls(*(QueueClient(url, n, credential=cred) for n in names))
        raise RuntimeError(NOT_CONFIGURED)

    def enqueue(self, msg: Mapping[str, Any]) -> None:
        self.jobs.send_message(encode(msg))

    def receive(self, max_messages: int, visibility_timeout: int) -> list[QueueMessage]:
        received = self.jobs.receive_messages(
            messages_per_page=max_messages,  # one request (the service allows up to 32)
            max_messages=max_messages,
            visibility_timeout=visibility_timeout,
        )
        return [
            QueueMessage(
                id=m.id,
                pop_receipt=m.pop_receipt,
                content=str(m.content),
                dequeue_count=int(m.dequeue_count or 1),
            )
            for m in received  # max_messages caps the total over all pages
        ]

    def renew(self, msg: QueueMessage, visibility_timeout: int) -> QueueMessage:
        # No content: the service keeps the message's text and only moves its visibility.
        updated = self.jobs.update_message(
            msg.id, msg.pop_receipt, visibility_timeout=visibility_timeout
        )
        return replace(msg, pop_receipt=updated.pop_receipt)

    def delete(self, msg: QueueMessage) -> None:
        self.jobs.delete_message(msg.id, msg.pop_receipt)

    def to_poison(self, msg: QueueMessage) -> None:
        # Copy first: if the delete then fails, the message is in both queues, never in neither.
        self.poison.send_message(msg.content)
        self.delete(msg)


@lru_cache
def get_ingest_queue() -> IngestQueue:
    return AzureIngestQueue.from_settings()
