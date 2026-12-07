"""The queue client's settings and message format (round trips: tests/integration)."""

import json
from collections.abc import Iterator

import pytest

from taxlens.config import settings
from taxlens.storage.queue import AzureIngestQueue, encode, get_ingest_queue


@pytest.fixture(autouse=True)
def fresh() -> Iterator[None]:
    get_ingest_queue.cache_clear()
    yield
    get_ingest_queue.cache_clear()


def test_messages_are_compact_sorted_json() -> None:
    assert encode({"workspace_id": "ws-a", "document_id": "d1"}) == (
        '{"document_id":"d1","workspace_id":"ws-a"}'
    )
    assert json.loads(encode({"a": 1})) == {"a": 1}


def test_without_storage_settings_the_queue_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_queue_url", None)
    with pytest.raises(RuntimeError, match="AZURE_STORAGE_QUEUE_URL"):
        get_ingest_queue()


def test_a_queue_url_uses_the_managed_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "azure_storage_connection_string", None)
    monkeypatch.setattr(settings, "azure_storage_queue_url", "https://st.queue.core.windows.net")
    created: list[tuple[str, str, object]] = []

    class Client:
        def __init__(self, url: str, name: str, *, credential: object) -> None:
            created.append((url, name, credential))

    monkeypatch.setattr("azure.storage.queue.QueueClient", Client)
    monkeypatch.setattr("taxlens.storage.queue.azure_credential", lambda: "identity")
    q = AzureIngestQueue.from_settings()
    assert [name for _, name, _ in created] == [settings.ingest_queue, settings.poison_queue]
    assert {c for *_, c in created} == {"identity"}
    assert q.jobs is not q.poison


class Sent:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.deleted: list[tuple[str, str]] = []

    def send_message(self, content: str) -> None:
        self.sent.append(content)

    def delete_message(self, mid: str, receipt: str) -> None:
        self.deleted.append((mid, receipt))


def test_to_poison_copies_before_it_deletes() -> None:
    from taxlens.storage.queue import QueueMessage

    jobs, poison = Sent(), Sent()
    order: list[str] = []
    poison.send_message = lambda c: order.append("copy")  # type: ignore[method-assign]
    jobs.delete_message = lambda m, r: order.append("delete")  # type: ignore[method-assign]
    AzureIngestQueue(jobs, poison).to_poison(QueueMessage("m1", "r1", "{}", 6))
    assert order == ["copy", "delete"]
