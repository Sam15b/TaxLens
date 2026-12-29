"""QA nodes: retrieve → generate → check_citations, and the not_found exit.

Dependencies (vector store, query embedder, chat model) are reached through the small getters
below, so tests swap in fakes with ``monkeypatch.setattr(qa, "get_store", ...)``.
"""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from taxlens.agent.citations import is_not_found, validate
from taxlens.agent.prompts import NOT_FOUND, QA_SYSTEM, qa_user_message, source_title
from taxlens.agent.state import Citation, TaxLensState
from taxlens.config import settings
from taxlens.retrieval.base import SearchHit, VectorStore
from taxlens.retrieval.rerank import get_reranker, rerank
from taxlens.storage.models import PUBLIC_WORKSPACE_ID


def get_store() -> VectorStore:
    from taxlens.retrieval.factory import get_vector_store

    return get_vector_store()


def get_query_vector(text: str) -> list[float]:
    from taxlens.llm.embeddings import embed_query

    return embed_query(text)


def get_llm() -> Any:
    from taxlens.llm.providers import get_chat_model

    return get_chat_model()


def message_text(message: Any) -> str:
    """The text of a chat reply (some providers return a list of content parts)."""
    content = getattr(message, "content", message)
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content)
    return str(content)


def search_workspaces(workspace_id: str | None) -> list[str]:
    """What a question searches: the caller's workspace (if any) and the public corpus.

    Each id maps to exactly one namespace (``ws-<id>`` or ``public``), so this list is the whole of
    what retrieval can reach. ``workspace_id`` must already be checked for membership.
    """
    if workspace_id is None or workspace_id == PUBLIC_WORKSPACE_ID:
        return [PUBLIC_WORKSPACE_ID]
    return [workspace_id, PUBLIC_WORKSPACE_ID]


def citation_for(ref: int, hit: SearchHit) -> Citation:
    m = hit.metadata
    return Citation(
        ref=f"S{ref}",
        chunk_id=hit.chunk_id,
        title=source_title(hit),
        doc_type=str(m.get("doc_type", "")),
        section=m.get("section"),
        page=m.get("page"),
        issued_on=m.get("issued_on"),
        source_url=m.get("source_url"),
        workspace_id=str(m.get("workspace_id") or PUBLIC_WORKSPACE_ID),
    )


def retrieve(state: TaxLensState) -> dict[str, Any]:
    question = state["masked_question"]
    k = state.get("top_k") or settings.retrieval_k
    reranker = get_reranker()
    hits = get_store().hybrid_search(
        query_text=question,
        query_vector=get_query_vector(question),
        workspace_ids=state["workspace_ids"],
        k=max(k, settings.rerank_candidates) if reranker else k,
        filters=state.get("filters"),
    )
    if reranker:
        hits = rerank(question, hits, k, reranker)
    return {"hits": hits}


def generate(state: TaxLensState) -> dict[str, Any]:
    """One answer attempt. From the second attempt on, the prompt carries the retry hint."""
    attempts = state.get("attempts", 0) + 1
    prompt = qa_user_message(state["masked_question"], state["hits"], retry=attempts > 1)
    reply = get_llm().invoke([SystemMessage(QA_SYSTEM), HumanMessage(prompt)])
    return {"answer": message_text(reply).strip(), "attempts": attempts, **_usage(state, reply)}


def _usage(state: TaxLensState, reply: Any) -> dict[str, int]:
    """The reply's token counts added to the running totals (nothing if the model reports none)."""
    usage = getattr(reply, "usage_metadata", None)
    if not usage:
        return {}
    return {
        "prompt_tokens": state.get("prompt_tokens", 0) + int(usage.get("input_tokens", 0)),
        "completion_tokens": state.get("completion_tokens", 0) + int(usage.get("output_tokens", 0)),
    }


def check_citations(state: TaxLensState) -> dict[str, Any]:
    """Sets ``cited`` (the validated source numbers) or ``error``; the graph retries on error."""
    hits = state["hits"]
    ok, refs = validate(state["answer"], len(hits))
    if not ok:
        return {"cited": None, "error": "invalid citations"}
    if is_not_found(state["answer"]):
        return {"answer": NOT_FOUND, "cited": [], "error": None}
    return {"cited": refs, "error": None}  # output_guard turns these into citations


def not_found(state: TaxLensState) -> dict[str, Any]:
    """The exit when retrieval finds nothing or citations keep failing: no unsupported claims."""
    return {"answer": NOT_FOUND, "cited": [], "error": None}
