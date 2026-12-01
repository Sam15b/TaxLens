"""The guards: what enters the graph state, what leaves it, and what stays in the PII scope."""

import contextvars
from typing import Any

import pytest

from taxlens.agent import graph
from taxlens.agent.nodes import guards
from taxlens.ingestion.pipeline import load_sources
from taxlens.retrieval.base import SearchFilters
from taxlens.security.context import RequestPII, current_pii, pii_scope
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa
from tests.pii import aadhaar

PAN = "AAAPZ1234C"
AADHAAR = aadhaar("29990000111")
PHONE = "+91 98765 43210"
QUESTION = f"TDS on fees paid to PAN {PAN}, Aadhaar {AADHAAR}, phone {PHONE}?"
MASKED = "TDS on fees paid to PAN <IN_PAN_1>, Aadhaar <IN_AADHAAR_1>, phone <PHONE_NUMBER_1>?"
CITED = "Section 194J requires TDS at 10% on fees for professional services [S1]."


@pytest.fixture
def store() -> FakeVectorStore:
    s = FakeVectorStore()
    s.upsert(corpus_chunks())
    return s


# ── the PII scope ────────────────────────────────────────────────────────────


def test_scope_is_per_request_and_cleared_at_the_end() -> None:
    with pii_scope("first") as outer:
        outer.mapping["<IN_PAN_1>"] = PAN
        with pii_scope("second") as inner:
            assert current_pii() is inner and inner.mapping == {}
        assert current_pii() is outer
        copied = contextvars.copy_context()
    assert outer.mapping == {} and outer.question == ""
    leftover = copied.run(current_pii)  # a copied context still refers to the object
    assert leftover.mapping == {} and leftover.question == ""


def test_scope_is_cleared_after_an_error() -> None:
    with pytest.raises(ValueError), pii_scope(QUESTION) as pii:
        pii.mapping["<IN_PAN_1>"] = PAN
        raise ValueError
    assert pii.mapping == {} and pii.question == ""


def test_no_scope_stops_the_request_instead_of_answering_unmasked() -> None:
    with pytest.raises(RuntimeError, match="no PII scope"):
        guards.input_guard({})


def test_repr_shows_no_original() -> None:
    assert repr(RequestPII(QUESTION, {"<IN_PAN_1>": PAN})) == "RequestPII()"


# ── input_guard ──────────────────────────────────────────────────────────────


def test_input_guard_masks_and_keeps_the_mapping_out_of_the_state() -> None:
    with pii_scope(QUESTION) as pii:
        out = guards.input_guard({})
        assert out == {"masked_question": MASKED, "attempts": 0}
        assert pii.mapping == {
            "<IN_PAN_1>": PAN,
            "<IN_AADHAAR_1>": AADHAAR,
            "<PHONE_NUMBER_1>": PHONE,
        }


def test_the_state_holds_only_masked_text(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    """Every state the graph ever has, its input included: that is what tracing exports."""
    wire_qa(monkeypatch, store, ScriptedChatModel(CITED))
    states: list[Any] = [{"mode": "ask", "workspace_ids": ["public"]}]
    with pii_scope(QUESTION):
        states += graph.build_graph().stream(states[0], stream_mode="values")
    assert states[-1]["masked_question"] == MASKED and states[-1]["citations"]
    for original in (PAN, AADHAAR, PHONE):
        assert original not in repr(states)


def test_question_is_not_in_the_graph_input(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs: list[Any] = []

    class Recorder:
        def invoke(self, state: Any) -> dict[str, Any]:
            inputs.append(state)
            assert current_pii().question == QUESTION
            return {}

    monkeypatch.setattr(graph, "get_graph", Recorder)
    graph.answer_question(QUESTION, workspace_ids=["public"], top_k=3)
    assert inputs == [
        {"mode": "ask", "workspace_ids": ["public"], "filters": None, "attempts": 0, "top_k": 3}
    ]


def test_free_text_filter_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[SearchFilters] = []

    class Recorder:
        def invoke(self, state: Any) -> dict[str, Any]:
            seen.append(state["filters"])
            return {}

    monkeypatch.setattr(graph, "get_graph", Recorder)
    acts = {s["act"] for s in load_sources().values() if s.get("act")}
    assert acts
    for act in [*acts, f"Act of {PAN}"]:
        filters = SearchFilters(doc_types=["act"], act=act)
        graph.answer_question("q?", workspace_ids=["public"], filters=filters)
    assert {f.act for f in seen[:-1]} == acts  # real Act names pass unchanged
    assert PAN not in repr(seen[-1]) and seen[-1].doc_types == ["act"]


@pytest.mark.parametrize("hidden", ["\u200b", "\u00ad", "\u2060", "\u200d", "\ufeff", "\u202e"])
def test_invisible_characters_do_not_hide_a_value(hidden: str) -> None:
    with pii_scope(f"TDS for PAN {PAN[:5]}{hidden}{PAN[5:]}?"):
        out = guards.input_guard({})
    assert out["masked_question"] == "TDS for PAN <IN_PAN_1>?"


def test_hindi_joiners_survive() -> None:
    hindi = "\u0915\u094d\u200d\u0937 \u0915\u094d\u200c\u0937"
    with pii_scope(hindi):
        assert guards.input_guard({})["masked_question"] == hindi
