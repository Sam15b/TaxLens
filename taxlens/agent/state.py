"""The LangGraph state every node reads and updates (docs/01-architecture.md § 1.5).

The original question and the placeholder mapping are deliberately NOT in the state. LangGraph
state is what checkpointers persist and what tracing exports, so anything in it, the initial
input included, can end up in Phoenix, LangSmith or a checkpoint store. They live in a
request-scoped contextvar instead (``taxlens.security.context``), so the original PII never
leaves the process that is answering the request.
"""

from typing import Any, Literal, TypedDict

from taxlens.retrieval.base import SearchFilters, SearchHit

Route = Literal["qa", "calc", "review", "refuse"]


class Citation(TypedDict):
    ref: str  # "S1"
    chunk_id: str
    title: str  # "Income-tax Act, 2025 — s. 123"
    doc_type: str
    section: str | None
    page: int | None
    issued_on: str | None  # ISO date
    source_url: str | None
    workspace_id: str  # where the source came from: "public" or the client's workspace


class TaxLensState(TypedDict, total=False):
    request_id: str
    user_id: str
    workspace_ids: list[str]  # client workspace + "public"
    mode: Literal["ask", "review"]  # set by the endpoint
    masked_question: str  # set by input_guard; the only form of the question nodes can see
    document_id: str  # review mode: the document under review ...
    document_workspace_id: str  # ... and the workspace it is in (membership already checked)
    expected_chunks: int  # review mode: how many chunks the document was indexed with
    document_type: str  # review mode: set by the review node
    summary: str  # review mode (masked)
    filters: SearchFilters | None
    top_k: int
    route: Route
    route_reason: str
    hits: list[SearchHit]
    answer: str
    cited: list[int] | None  # validated source numbers; None while the answer fails the check
    citations: list[Citation]
    calculation: dict[str, Any] | None  # calc route: the TaxResult
    findings: list[dict[str, Any]]  # review mode
    attempts: int
    error: str | None
    disclaimer: str
    pii_entity_counts: dict[str, int]  # set by input_guard: types and counts only, for the audit
    prompt_tokens: int  # summed over answer attempts, for the audit row
    completion_tokens: int
