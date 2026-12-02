"""Tracing: off without an endpoint; with one, an /ask is one trace with a span per graph node.

Phoenix's ``register`` is swapped for a TracerProvider with an in-memory exporter, so the test
checks the real OpenInference instrumentation without a collector.
"""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from taxlens.agent.graph import get_graph
from taxlens.agent.prompts import PROMPT_VERSION
from taxlens.observability import tracing
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa

CITED = "Section 194J requires TDS at 10% on fees for professional services [S1]."


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    import phoenix.otel

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    registered: dict[str, object] = {}

    def fake_register(**kwargs: object) -> TracerProvider:
        registered.update(kwargs)
        return provider

    monkeypatch.setattr(phoenix.otel, "register", fake_register)
    assert tracing.setup_tracing("taxlens-test", endpoint="http://phoenix.test/v1/traces")
    assert registered["project_name"] == "taxlens-test"
    assert registered["endpoint"] == "http://phoenix.test/v1/traces"
    yield memory
    tracing.reset_tracing()


def _by_name(spans: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {s.name: s for s in spans}


def test_tracing_is_off_without_an_endpoint() -> None:
    assert tracing.setup_tracing(endpoint="") is False
    assert tracing._provider is None
    with tracing.request_span("ask", route="qa") as span:
        assert not span.is_recording()
        assert tracing.current_trace_id() is None


def test_setup_is_idempotent(exporter: InMemorySpanExporter) -> None:
    assert tracing.setup_tracing(endpoint="http://other.test") is True  # keeps the first provider


def test_ask_is_one_trace_with_node_spans(
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    api_app: FastAPI,
    auth_headers: dict[str, str],
) -> None:
    store = FakeVectorStore()
    store.upsert(corpus_chunks())
    wire_qa(monkeypatch, store, ScriptedChatModel(CITED))
    get_graph.cache_clear()

    r = TestClient(api_app, headers=auth_headers).post(
        "/ask", json={"question": "TDS rate on fees?"}, headers={"X-Request-Id": "req-42"}
    )
    assert r.status_code == 200

    spans = exporter.get_finished_spans()
    named = _by_name(spans)
    for node in ("ask", "route", "retrieve", "generate", "check_citations"):
        assert node in named, f"no {node!r} span in {sorted(named)}"
    root = named["ask"]
    assert root.parent is None
    assert root.attributes is not None
    assert root.attributes["prompt_version"] == PROMPT_VERSION
    assert root.attributes["route"] == "qa"
    assert root.attributes["request_id"] == "req-42"
    assert {s.context.trace_id for s in spans} == {root.context.trace_id}  # all one trace
    assert r.json()["trace_id"] == format(root.context.trace_id, "032x")  # findable in Phoenix


def test_question_text_is_not_a_root_span_attribute(
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    api_app: FastAPI,
    auth_headers: dict[str, str],
) -> None:
    store = FakeVectorStore()
    store.upsert(corpus_chunks())
    wire_qa(monkeypatch, store, ScriptedChatModel(CITED))
    get_graph.cache_clear()
    TestClient(api_app, headers=auth_headers).post("/ask", json={"question": "TDS rate on fees?"})
    root = _by_name(exporter.get_finished_spans())["ask"]
    assert root.attributes is not None
    assert all("TDS rate" not in str(v) for v in root.attributes.values())
