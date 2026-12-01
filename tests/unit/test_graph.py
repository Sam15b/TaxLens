"""The answer graph end to end with FakeVectorStore and a scripted chat model."""

from typing import Any

import pytest

from taxlens.agent.graph import MAX_ATTEMPTS, answer_question, build_graph
from taxlens.agent.prompts import DISCLAIMER, NOT_FOUND, REFUSAL, RETRY_HINT
from taxlens.security.context import pii_scope
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa

CITED = "Section 194J of the Income-tax Act, 1961 requires TDS at 10% on professional fees [S1]."


@pytest.fixture
def store() -> FakeVectorStore:
    s = FakeVectorStore()
    s.upsert(corpus_chunks())
    return s


def ask(question: str, workspaces: list[str] | None = None) -> dict[str, Any]:
    return answer_question(question, workspace_ids=workspaces or ["public"])


def test_cited_answer(monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore) -> None:
    llm = ScriptedChatModel(CITED)
    wire_qa(monkeypatch, store, llm)
    out = ask("What is the TDS rate on professional fees?")
    assert out["answer"] == CITED and out["attempts"] == 1
    [c] = out["citations"]
    assert c["ref"] == "S1" and c["chunk_id"] == "ita-1961#00000"
    assert c["title"] == "Income-tax Act, 1961 — s. 194J" and c["page"] == 10
    assert c["source_url"] == "https://example.gov.in/ita-1961.pdf"
    system, human = llm.prompts[0]
    assert "Answer ONLY using the sources" in system.content
    assert '<source id="S1" title="Income-tax Act, 1961 — s. 194J"' in human.content
    assert RETRY_HINT not in human.content


def test_uncited_answer_is_retried_once(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    llm = ScriptedChatModel("TDS is 10% on professional fees.", CITED)
    wire_qa(monkeypatch, store, llm)
    out = ask("TDS on professional fees?")
    assert out["answer"] == CITED and out["attempts"] == 2
    assert RETRY_HINT in llm.prompts[1][1].content


def test_persistent_bad_citations_end_not_found(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    llm = ScriptedChatModel(*["TDS is 10% [S9]."] * MAX_ATTEMPTS)
    wire_qa(monkeypatch, store, llm)
    out = ask("TDS on professional fees?")
    assert (out["answer"], out["citations"], out["attempts"]) == (NOT_FOUND, [], MAX_ATTEMPTS)


def test_model_saying_not_found_is_accepted(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel(f'"{NOT_FOUND}"'))
    out = ask("What is the GST rate on gold?")
    assert (out["answer"], out["citations"]) == (NOT_FOUND, [])


def test_no_hits_skips_the_llm(monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore) -> None:
    llm = ScriptedChatModel()
    wire_qa(monkeypatch, store, llm)
    out = ask("TDS on fees?", workspaces=["empty-workspace"])
    assert (out["answer"], out["citations"]) == (NOT_FOUND, []) and llm.prompts == []


def test_masked_question_is_what_leaves_the_process(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    llm = ScriptedChatModel(CITED)
    wire_qa(monkeypatch, store, llm)
    out = ask("TDS on fees paid by PAN ABCDE1234F?")
    assert out["masked_question"] == "TDS on fees paid by PAN <IN_PAN_1>?"
    human = llm.prompts[0][1].content
    assert "<IN_PAN_1>" in human and "ABCDE1234F" not in human


def test_refuse_route_answers_politely_without_the_answer_model(
    monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore
) -> None:
    llm = ScriptedChatModel()
    router = wire_qa(monkeypatch, store, llm, route="refuse")
    out = ask("Write me a poem about cricket.")
    assert out["answer"] == REFUSAL and out["citations"] == [] and out["disclaimer"] == DISCLAIMER
    assert router.calls == 1 and llm.prompts == []


def test_output_guard_maps_refs_to_citations_and_drops_bad_ones() -> None:
    from taxlens.agent.nodes.guards import output_guard
    from taxlens.retrieval.base import SearchHit

    hits = [
        SearchHit(
            f"d#{i:05d}", "d", "text", 1.0, {"doc_type": "act", "act": "A", "section": str(i)}
        )
        for i in range(2)
    ]
    out = output_guard({"route": "qa", "hits": hits, "cited": [2, 7]})
    assert [c["chunk_id"] for c in out["citations"]] == ["d#00001"]
    assert out["citations"][0]["ref"] == "S2" and out["citations"][0]["title"] == "A — s. 1"
    assert out["disclaimer"] == DISCLAIMER


UNCITED = "TDS is 10% on professional fees."
QA_START = ["input_guard", "route", "retrieve"]


@pytest.mark.parametrize(
    ("name", "mode", "route", "replies", "workspaces", "path"),
    [
        ("qa-ok", "ask", "qa", [CITED], None, [*QA_START, "generate", "check_citations"]),
        (
            "qa-retry-ok",
            "ask",
            "qa",
            [UNCITED, CITED],
            None,
            [*QA_START, "generate", "check_citations", "generate", "check_citations"],
        ),
        (
            "qa-fail",
            "ask",
            "qa",
            [UNCITED, UNCITED],
            None,
            [*QA_START, "generate", "check_citations", "generate", "check_citations", "not_found"],
        ),
        ("qa-no-hits", "ask", "qa", [], ["nobody"], [*QA_START, "not_found"]),
        ("calc", "ask", "calc", [], None, ["input_guard", "route", "calc"]),
        ("review", "review", "qa", [], None, ["input_guard", "route", "review"]),
        ("refuse", "ask", "refuse", [], None, ["input_guard", "route"]),
    ],
)
def test_every_graph_path(
    monkeypatch: pytest.MonkeyPatch,
    store: FakeVectorStore,
    name: str,
    mode: str,
    route: str,
    replies: list[str],
    workspaces: list[str] | None,
    path: list[str],
) -> None:
    llm = ScriptedChatModel(*replies)
    router = wire_qa(monkeypatch, store, llm, route=route)
    state = {"mode": mode, "workspace_ids": workspaces or ["public"]}
    visited, final = [], {}
    with pii_scope("TDS on professional fees?"):
        for update in build_graph().stream(state, stream_mode="updates"):
            for node, values in update.items():
                visited.append(node)
                final.update(values or {})
    assert visited == [*path, "output_guard"], name
    assert llm.replies == []  # every scripted reply was used, and no more
    assert router.calls == (0 if mode == "review" else 1)
    assert final["disclaimer"] == DISCLAIMER
