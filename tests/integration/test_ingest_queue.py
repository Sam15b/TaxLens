"""AzureIngestQueue against Azurite, on throwaway queues.

docker compose up -d azurite        # or: npx azurite --location var/azurite
uv run pytest -m integration tests/integration/test_ingest_queue.py -q
"""

import json
import time
from collections.abc import Iterator
from uuid import uuid4

import pytest
from azure.core.exceptions import HttpResponseError
from pydantic import SecretStr

from taxlens.config import settings
from taxlens.storage.queue import AzureIngestQueue
from tests.integration.test_blob_store import AZURITE, azurite_running

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not azurite_running(10001), reason="Azurite is not running"),
]


@pytest.fixture
def queue(monkeypatch: pytest.MonkeyPatch) -> Iterator[AzureIngestQueue]:
    suffix = uuid4().hex[:12]
    monkeypatch.setattr(settings, "azure_storage_connection_string", SecretStr(AZURITE))
    monkeypatch.setattr(settings, "ingest_queue", f"jobs-{suffix}")
    monkeypatch.setattr(settings, "poison_queue", f"poison-{suffix}")
    q = AzureIngestQueue.from_settings()
    yield q
    q.jobs.delete_queue()
    q.poison.delete_queue()


def test_enqueue_receive_delete_round_trip(queue: AzureIngestQueue) -> None:
    queue.enqueue({"workspace_id": "ws-a", "document_id": "doc-1"})

    [msg] = queue.receive(max_messages=8, visibility_timeout=30)
    assert json.loads(msg.content) == {"workspace_id": "ws-a", "document_id": "doc-1"}
    assert msg.dequeue_count == 1
    assert queue.receive(max_messages=8, visibility_timeout=30) == []  # hidden while it's worked on

    queue.delete(msg)
    assert queue.jobs.get_queue_properties().approximate_message_count == 0


def test_a_failed_message_comes_back_with_a_higher_dequeue_count(
    queue: AzureIngestQueue,
) -> None:
    queue.enqueue({"workspace_id": "ws-a", "document_id": "doc-1"})
    [first] = queue.receive(max_messages=1, visibility_timeout=1)
    time.sleep(1.5)  # not deleted: it becomes visible again
    [again] = queue.receive(max_messages=1, visibility_timeout=30)
    assert again.id == first.id and again.dequeue_count == 2


def test_a_renewed_message_stays_hidden_and_keeps_its_content(queue: AzureIngestQueue) -> None:
    queue.enqueue({"workspace_id": "ws-a", "document_id": "doc-1"})
    [msg] = queue.receive(max_messages=1, visibility_timeout=2)

    renewed = queue.renew(msg, 30)

    time.sleep(2.5)  # past the first timeout
    assert queue.receive(max_messages=1, visibility_timeout=30) == []
    with pytest.raises(HttpResponseError):  # the first receipt is dead: only the new one deletes
        queue.delete(msg)
    queue.renew(renewed, 0)  # visible again at once
    [again] = queue.receive(max_messages=1, visibility_timeout=30)
    assert json.loads(again.content) == {"workspace_id": "ws-a", "document_id": "doc-1"}


def test_to_poison_moves_the_message(queue: AzureIngestQueue) -> None:
    queue.enqueue({"workspace_id": "ws-a", "document_id": "doc-1"})
    [msg] = queue.receive(max_messages=1, visibility_timeout=30)

    queue.to_poison(msg)

    assert queue.jobs.get_queue_properties().approximate_message_count == 0
    [poisoned] = list(queue.poison.receive_messages(max_messages=1))
    assert json.loads(poisoned.content) == {"workspace_id": "ws-a", "document_id": "doc-1"}


def test_queues_that_exist_are_reused(queue: AzureIngestQueue) -> None:
    again = AzureIngestQueue.from_settings()  # create_queue on an existing queue is fine
    queue.enqueue({"document_id": "d", "workspace_id": "w"})
    assert len(again.receive(max_messages=8, visibility_timeout=30)) == 1
