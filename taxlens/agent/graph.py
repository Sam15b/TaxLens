"""The answer graph (docs/01-architecture.md § 1.4).

    input_guard → route, then by route:
      qa:     retrieve → generate → check_citations → ok: output_guard
                                                   → retry: generate (once)
                                                   → fail: not_found → output_guard
      calc:   calc → output_guard
      review: review → output_guard
      refuse: output_guard
    output_guard → END

An answer whose citations don't check out is regenerated once with a retry hint; if it still
fails, the graph answers NOT_FOUND rather than an unsupported claim. Retrieval that finds
nothing skips the LLM. A refusal never reaches the answer model.
"""

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from taxlens.agent.nodes import calc, guards, qa, review, router
from taxlens.agent.state import TaxLensState
from taxlens.retrieval.base import SearchFilters
from taxlens.security.context import pii_scope
from taxlens.security.pii import get_masker
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

MAX_ATTEMPTS = 2


def _after_route(s: TaxLensState) -> str:
    return s.get("route", "refuse")


def _after_retrieve(s: TaxLensState) -> str:
    return "generate" if s.get("hits") else "not_found"


def _after_citations(s: TaxLensState) -> str:
    if s.get("cited") is not None and not s.get("error"):
        return "ok"
    return "retry" if s.get("attempts", 0) < MAX_ATTEMPTS else "fail"


def build_graph() -> Any:
    g = StateGraph(TaxLensState)
    g.add_node("input_guard", guards.input_guard)
    g.add_node("route", router.route)
    g.add_node("retrieve", qa.retrieve)
    g.add_node("generate", qa.generate)
    g.add_node("check_citations", qa.check_citations)
    g.add_node("not_found", qa.not_found)
    g.add_node("calc", calc.run)
    g.add_node("review", review.run)
    g.add_node("output_guard", guards.output_guard)

    g.add_edge(START, "input_guard")
    g.add_edge("input_guard", "route")
    g.add_conditional_edges(
        "route",
        _after_route,
        {"qa": "retrieve", "calc": "calc", "review": "review", "refuse": "output_guard"},
    )
    g.add_conditional_edges(
        "retrieve", _after_retrieve, {"generate": "generate", "not_found": "not_found"}
    )
    g.add_edge("generate", "check_citations")
    g.add_conditional_edges(
        "check_citations",
        _after_citations,
        {"ok": "output_guard", "retry": "generate", "fail": "not_found"},
    )
    g.add_edge("not_found", "output_guard")
    g.add_edge("calc", "output_guard")
    g.add_edge("review", "output_guard")
    g.add_edge("output_guard", END)
    return g.compile()


@lru_cache
def get_graph() -> Any:
    return build_graph()


def answer_question(
    question: str,
    *,
    workspace_ids: Sequence[str],
    filters: SearchFilters | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run the graph on one question. The way in for every caller: the question goes into the PII
    scope and never into the graph's input, which is traced. The unmasked answer comes back the
    same way and is put into the result only after the graph, and its trace, have ended."""
    if filters and filters.act:  # free text, and filters are part of the traced state
        filters = replace(filters, act=get_masker().mask(filters.act).text)
    state: TaxLensState = {
        "mode": "ask",
        "workspace_ids": list(workspace_ids),
        "filters": filters,
        "attempts": 0,
    }
    if top_k is not None:
        state["top_k"] = top_k
    with pii_scope(question) as pii:
        result = dict(get_graph().invoke(state))
        if pii.answer is not None:
            result["answer"] = pii.answer
    return result


def review_document(
    document_id: str, *, workspace_id: str, focus: str | None = None, expected_chunks: int = 0
) -> dict[str, Any]:
    """Review one indexed document of ``workspace_id`` (membership already checked). The focus,
    like a question, goes into the PII scope: ``input_guard`` masks it and checks it for prompt
    injection. The result stays masked. Raises ``DocumentIncompleteError`` when the store returns
    fewer than ``expected_chunks`` chunks."""
    state: TaxLensState = {
        "mode": "review",
        "workspace_ids": [workspace_id, PUBLIC_WORKSPACE_ID],
        "document_id": document_id,
        "document_workspace_id": workspace_id,
        "expected_chunks": expected_chunks,
        "attempts": 0,
    }
    with pii_scope(focus or ""):
        return dict(get_graph().invoke(state))
