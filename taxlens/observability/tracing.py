"""Runtime tracing: Phoenix over OpenTelemetry, with the OpenInference instrumentors.

``setup_tracing()`` registers a Phoenix tracer provider and instruments LangChain (so every
LangGraph node, LLM call and retriever becomes a span) and LlamaIndex (the ingestion pipeline).
It does nothing when ``PHOENIX_COLLECTOR_ENDPOINT`` is empty, so tests and CI run untraced.

``request_span()`` opens the root span of one API request. The LangChain spans of the graph run
nest under it, and it carries the ``prompt_version`` and ``route`` attributes so Phoenix can
filter on them. ``current_trace_id()`` is what ``/ask`` returns as ``trace_id``.

LangSmith is for datasets and experiments, not runtime tracing: keep ``LANGSMITH_TRACING=false``
(the free Developer plan has a monthly trace limit). See docs/06-evaluation.md § 6.6.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

from taxlens.config import settings

log = logging.getLogger(__name__)

_provider: Any = None  # the registered TracerProvider, once setup_tracing() has run


def setup_tracing(service_name: str = "taxlens-api", endpoint: str | None = None) -> bool:
    """Send traces to Phoenix. Returns False (and does nothing) without a collector endpoint.

    Safe to call more than once: only the first call registers and instruments.
    """
    global _provider
    endpoint = settings.phoenix_collector_endpoint if endpoint is None else endpoint
    if not endpoint:
        return False
    if _provider is not None:
        return True
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
    from phoenix.otel import register

    _provider = register(project_name=service_name, endpoint=endpoint, batch=True, verbose=False)
    LangChainInstrumentor().instrument(tracer_provider=_provider)
    LlamaIndexInstrumentor().instrument(tracer_provider=_provider)
    log.info("tracing to Phoenix project %s", service_name)
    return True


def reset_tracing() -> None:
    """Undo setup_tracing() (tests only): uninstrument and forget the provider."""
    global _provider
    if _provider is None:
        return
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

    LangChainInstrumentor().uninstrument()
    LlamaIndexInstrumentor().uninstrument()
    _provider = None


def _tracer() -> trace.Tracer:
    if _provider is not None:
        return _provider.get_tracer("taxlens")  # type: ignore[no-any-return]
    return trace.get_tracer("taxlens")  # a no-op tracer until a provider is registered


@contextmanager
def request_span(name: str, **attributes: str | int | float | bool) -> Iterator[trace.Span]:
    """The root span of one request; the graph's LangChain spans nest under it.

    Never put the question or document text in ``attributes``: ids, versions and routes only.
    """
    with _tracer().start_as_current_span(name) as span:
        span.set_attribute("openinference.span.kind", "CHAIN")
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield span


def current_trace_id() -> str | None:
    """The current OpenTelemetry trace id as 32 hex characters, or None when not tracing."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
