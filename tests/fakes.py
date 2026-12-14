"""In-memory test doubles, so unit tests need no Pinecone key or LLM."""

import json
import os
import re
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError
from langchain_core.messages import AIMessage

from taxlens.retrieval.base import ChunkRecord
from taxlens.retrieval.memory_store import InMemoryStore
from taxlens.storage.queue import QueueMessage, encode

# The in-memory store lives in the package (the eval runner uses it too). Tests use this name.
FakeVectorStore = InMemoryStore


class FakeBlobStore:
    """Blobs in a dict. ``paths`` is the set of blob names, like the store's listing."""

    def __init__(self, *paths: str) -> None:
        self.blobs: dict[str, bytes] = dict.fromkeys(paths, b"")
        self.temp_files: list[Path] = []

    @property
    def paths(self) -> set[str]:
        return set(self.blobs)

    def upload(self, path: str, data: bytes) -> None:
        self.blobs[path] = data

    @contextmanager
    def download_to_temp(self, path: str) -> Iterator[Path]:
        if path not in self.blobs:
            raise FileNotFoundError(path)
        fd, name = tempfile.mkstemp(suffix=Path(path).suffix)
        os.close(fd)
        local = Path(name)
        local.write_bytes(self.blobs[path])
        self.temp_files.append(local)
        try:
            yield local
        finally:
            local.unlink(missing_ok=True)

    def delete(self, path: str) -> bool:
        return self.blobs.pop(path, None) is not None


class FakeIngestQueue:
    """An in-memory ingest queue. A received message stays hidden until it is deleted or
    ``expire()`` makes it visible again (its visibility timeout running out). Like the service, it
    accepts only the latest pop receipt."""

    def __init__(self) -> None:
        self.messages: dict[str, list[Any]] = {}  # id -> [content, dequeue_count, visible, receipt]
        self.poison: list[str] = []
        self._next = 0

    def enqueue(self, msg: Any) -> None:
        self.put(encode(msg))

    def put(self, content: str) -> None:
        """Enqueue raw text, like Event Grid does."""
        self._next += 1
        self.messages[f"m{self._next}"] = [content, 0, True, 0]

    def receive(self, max_messages: int, visibility_timeout: int) -> list[QueueMessage]:
        out = []
        for mid, m in self.messages.items():
            if m[2] and len(out) < max_messages:
                m[1] += 1
                m[2] = False
                m[3] += 1
                out.append(QueueMessage(mid, f"r{m[3]}", content=m[0], dequeue_count=m[1]))
        return out

    def expire(self) -> None:
        for m in self.messages.values():
            m[2] = True

    def _check(self, msg: QueueMessage) -> None:
        assert msg.pop_receipt == f"r{self.messages[msg.id][3]}", "PopReceiptMismatch"

    def renew(self, msg: QueueMessage, visibility_timeout: int) -> QueueMessage:
        self._check(msg)
        m = self.messages[msg.id]
        m[3] += 1
        return replace(msg, pop_receipt=f"r{m[3]}")

    def delete(self, msg: QueueMessage) -> None:
        self._check(msg)
        del self.messages[msg.id]

    def to_poison(self, msg: QueueMessage) -> None:
        self.poison.append(msg.content)
        self.delete(msg)

    @property
    def contents(self) -> list[str]:
        return [m[0] for m in self.messages.values()]


class ScriptedChatModel:
    """Replies with the given strings in order and records every prompt it was sent."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[Any] = []

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
        self.prompts.append(messages)
        return AIMessage(content=self.replies.pop(0))


def corpus_chunks() -> list[ChunkRecord]:
    """A tiny public corpus: 194J, 80C and a GST notification, with 2-d "embeddings"."""
    rows = [
        (
            "ita-1961",
            "194J",
            [1.0, 0.0],
            "Section 194J: TDS at 10% on fees for professional services.",
        ),
        (
            "ita-1961",
            "80C",
            [0.0, 1.0],
            "Section 80C: deduction up to Rs. 1,50,000 for LIC premia.",
        ),
        ("gst-12", None, [0.6, 0.8], "Notification 12/2017-Central Tax (Rate): exempt services."),
    ]
    return [
        ChunkRecord(
            id=f"{doc}#{n:05d}",
            workspace_id="public",
            document_id=doc,
            content=text,
            embedding=vec,
            doc_type="act" if section else "notification",
            act="Income-tax Act, 1961" if section else None,
            section=section,
            title=doc,
            page=10 + n,
            source_url=f"https://example.gov.in/{doc}.pdf",
        )
        for n, (doc, section, vec, text) in enumerate(rows)
    ]


class FixedRouter:
    """A structured router model that always decides ``route`` and counts its calls."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.calls = 0

    def invoke(self, prompt: Any, *args: Any, **kwargs: Any) -> Any:
        from taxlens.agent.nodes.router import RouteDecision

        self.calls += 1
        return RouteDecision(route=self.route, reason="test")  # type: ignore[arg-type]


def wire_qa(
    monkeypatch: Any, store: FakeVectorStore, llm: ScriptedChatModel, route: str = "qa"
) -> FixedRouter:
    """Point the graph at fakes: the router decides ``route``; 'fee'/'TDS' questions embed near
    194J, others near 80C."""
    from taxlens.agent.nodes import qa, router

    def vector(text: str) -> list[float]:
        return [1.0, 0.0] if ("fee" in text.lower() or "tds" in text.lower()) else [0.0, 1.0]

    from decimal import Decimal

    from langchain_core.runnables import RunnableLambda

    from taxlens.agent.nodes import calc

    extraction = calc.CalcExtraction(gross_income=Decimal(1_400_000))
    fixed = FixedRouter(route)
    monkeypatch.setattr(router, "get_router_llm", lambda: fixed)
    monkeypatch.setattr(calc, "get_extractor", lambda: RunnableLambda(lambda _: extraction))
    monkeypatch.setattr(qa, "get_store", lambda: store)
    monkeypatch.setattr(qa, "get_query_vector", vector)
    monkeypatch.setattr(qa, "get_llm", lambda: llm)
    return fixed


# ── Cosmos DB ─────────────────────────────────────────────────────────
_COSMOS_QUERY = re.compile(
    r"SELECT (?:TOP @(?P<top>\w+) )?(?P<fields>\*|c\.\w+(?:, c\.\w+)*) FROM c"
    r"(?: WHERE c\.(?P<where>\w+) = @(?P<param>\w+))?"
    r"(?: ORDER BY c\.(?P<order>\w+)(?P<desc> DESC)?)?$"
)


class FakeCosmosContainer:
    """The slice of ``azure.cosmos.ContainerProxy`` the repository uses, with the same errors.

    Items are stored as JSON round-trips (like the service), grouped by partition key value.
    ``cross_partition_queries`` counts fan-out queries, so tests can assert where they happen.
    """

    def __init__(self, name: str, partition_key: str) -> None:
        self.id = name
        self.partition_path = partition_key.lstrip("/")
        self.partitions: dict[str, dict[str, dict[str, Any]]] = {}
        self.cross_partition_queries = 0

    def _stored(self, body: dict[str, Any]) -> dict[str, Any]:
        item: dict[str, Any] = json.loads(json.dumps(body))
        item.update(_etag=str(uuid.uuid4()), _ts=int(time.time()), _rid="fake")
        return item

    def create_item(self, body: dict[str, Any]) -> dict[str, Any]:
        partition = self.partitions.setdefault(str(body[self.partition_path]), {})
        if body["id"] in partition:
            raise CosmosResourceExistsError(status_code=409, message="Conflict")
        partition[body["id"]] = self._stored(body)
        return dict(partition[body["id"]])

    def read_item(self, item: str, partition_key: str) -> dict[str, Any]:
        try:
            return dict(self.partitions[partition_key][item])
        except KeyError:
            raise CosmosResourceNotFoundError(status_code=404, message="NotFound") from None

    def delete_item(self, item: str, partition_key: str) -> None:
        self.read_item(item, partition_key)
        del self.partitions[partition_key][item]

    def patch_item(
        self, item: str, partition_key: str, patch_operations: list[dict[str, Any]]
    ) -> dict[str, Any]:
        current = self.read_item(item, partition_key)
        for operation in patch_operations:
            assert operation["op"] == "set", operation
            current[operation["path"].lstrip("/")] = operation["value"]
        self.partitions[partition_key][item] = self._stored(current)
        return dict(self.partitions[partition_key][item])

    def query_items(
        self,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        enable_cross_partition_query: bool | None = None,
    ) -> list[dict[str, Any]]:
        match = _COSMOS_QUERY.match(query)
        assert match, f"query not understood by the fake: {query}"
        values = {p["name"].lstrip("@"): p["value"] for p in parameters or []}
        if partition_key is not None:
            items = list(self.partitions.get(partition_key, {}).values())
        else:
            assert enable_cross_partition_query, "a query without a partition key must opt in"
            self.cross_partition_queries += 1
            items = [i for partition in self.partitions.values() for i in partition.values()]
        if match["where"]:
            items = [i for i in items if i.get(match["where"]) == values[match["param"]]]
        if match["order"]:
            items.sort(key=lambda i: i[match["order"]], reverse=bool(match["desc"]))
        if match["top"]:
            items = items[: values[match["top"]]]
        if match["fields"] != "*":
            names = [f.strip().removeprefix("c.") for f in match["fields"].split(",")]
            items = [{n: i[n] for n in names} for i in items]
        return [dict(i) for i in items]


class FakeCosmosDatabase:
    """``DatabaseProxy`` stand-in holding the containers of ``cosmos_repo.CONTAINERS``."""

    def __init__(self) -> None:
        from taxlens.storage.cosmos_repo import CONTAINERS

        self.containers = {name: FakeCosmosContainer(name, pk) for name, pk in CONTAINERS.items()}

    def get_container_client(self, name: str) -> FakeCosmosContainer:
        return self.containers[name]
