"""Reranking with fake rerankers: no model, no network."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from taxlens.agent.nodes import qa
from taxlens.config import Settings, settings
from taxlens.retrieval import rerank as rr
from taxlens.retrieval.base import SearchHit
from tests.fakes import FakeVectorStore, corpus_chunks

HITS = [SearchHit(f"d#{n}", "d", text, 1.0 - n / 10) for n, text in enumerate("abcd")]


def ids(hits: Sequence[SearchHit]) -> list[str]:
    return [h.content for h in hits]


def test_off_by_default() -> None:
    assert Settings(_env_file=None).rerank == "none"  # type: ignore[call-arg]
    assert rr.get_reranker() is None


def test_the_best_k_by_the_new_score_and_ties_keep_the_search_order() -> None:
    scores = {"a": 0.1, "b": 0.5, "c": 0.9, "d": 0.5}
    top = rr.rerank("q", HITS, 3, lambda _, texts: [scores[t] for t in texts])
    assert ids(top) == ["c", "b", "d"]
    assert top[0].score == 0.9


def test_nothing_to_rerank_calls_nothing() -> None:
    assert rr.rerank("q", [], 3, lambda *_: pytest.fail("called")) == []


def test_a_failure_keeps_the_search_order_and_does_not_log_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(question: str, texts: Sequence[str]) -> list[float]:
        raise RuntimeError(f"quota exceeded for {question}")

    assert ids(rr.rerank("private question", HITS, 2, broken)) == ["a", "b"]
    assert "RuntimeError" in caplog.text and "private" not in caplog.text


def test_a_wrong_number_of_scores_is_a_failure() -> None:
    assert ids(rr.rerank("q", HITS, 2, lambda *_: [1.0])) == ["a", "b"]


class Store(FakeVectorStore):
    def hybrid_search(self, **kwargs: Any) -> list[SearchHit]:
        self.asked_for = kwargs["k"]
        return super().hybrid_search(**kwargs)


@pytest.mark.parametrize(("mode", "asked_for"), [("none", 1), ("local", 20)])
def test_retrieve_fetches_the_candidates_only_when_reranking(
    monkeypatch: pytest.MonkeyPatch, mode: str, asked_for: int
) -> None:
    store = Store()
    store.upsert(corpus_chunks())
    monkeypatch.setattr(qa, "get_store", lambda: store)
    monkeypatch.setattr(qa, "get_query_vector", lambda _: [1.0, 0.0])  # nearest to 194J
    monkeypatch.setattr(settings, "rerank", mode)
    monkeypatch.setattr(rr, "local_scores", lambda _, texts: [float("80C" in t) for t in texts])
    state: Any = {"masked_question": "q", "workspace_ids": ["public"], "top_k": 1}
    [hit] = qa.retrieve(state)["hits"]
    assert store.asked_for == asked_for
    assert hit.metadata["section"] == ("194J" if mode == "none" else "80C")


def test_pinecone_scores_come_back_in_document_order(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def fake(**kwargs: Any) -> Any:
        sent.update(kwargs)
        rows = [(1, 0.9), (0, 0.2)]  # best first, as the API answers
        return SimpleNamespace(data=[SimpleNamespace(index=i, score=s) for i, s in rows])

    monkeypatch.setattr(rr, "_pinecone_inference", lambda: SimpleNamespace(rerank=fake))
    assert rr.pinecone_scores("q", ["a", "b"]) == [0.2, 0.9]
    assert sent["model"] == "bge-reranker-v2-m3" and sent["parameters"] == {"truncate": "END"}


def test_pinecone_client_offers_that_call() -> None:
    """The real SDK's signature, so a renamed argument fails here and not as a silent fallback."""
    import inspect

    from pinecone import Pinecone

    rerank = Pinecone(api_key=SecretStr("x").get_secret_value()).inference.rerank
    names = set(inspect.signature(rerank).parameters)
    assert {"model", "query", "documents", "return_documents", "parameters"} <= names
