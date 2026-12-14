"""Review mode: cited findings on an uploaded client document (docs/05-api-reference.md § 5.5).

1. Load the document's chunks from its workspace. They were masked at ingest, so the review only
   ever sees placeholders, and so does every trace of it. Chunks flagged as suspicious (a likely
   prompt injection) are left out.
2. Classify the document (structured output): its type, a short summary and search queries.
3. Retrieve the governing provisions from the ``public`` corpus only.
4. Generate findings (structured output). A finding must cite the retrieved sources: citations
   outside them are dropped, and a finding left with none is dropped too, as ``/ask`` drops an
   uncited answer. ``output_guard`` turns the cited source numbers into citations.

The output stays masked: ``output_guard`` unmasks ``/ask`` answers only.
"""

import logging
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from taxlens.agent.nodes import qa
from taxlens.agent.prompts import (
    NO_DOCUMENT_TEXT,
    REVIEW_SYSTEM,
    document_block,
    review_classify_prompt,
    review_user_message,
)
from taxlens.agent.state import TaxLensState
from taxlens.retrieval.base import SearchHit
from taxlens.storage.models import PUBLIC_WORKSPACE_ID

log = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = 24_000  # about 6k tokens: Form 16, notices and invoices fit whole
PER_QUERY_K = 4
MAX_SOURCES = 8
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
_REF = re.compile(r"\bS(\d{1,2})\b")

DocumentType = Literal[
    "tds_certificate",
    "income_tax_notice",
    "gst_notice",
    "invoice",
    "agreement",
    "tax_return",
    "other",
]
Severity = Literal["high", "medium", "low", "info"]


class DocumentIncompleteError(RuntimeError):
    """The store returned only some of the document's chunks (they aren't all visible yet). A review
    of part of a document would look like a clean bill of health for the rest."""


class DocumentClassification(BaseModel):
    document_type: DocumentType
    summary: str = Field(description="Two sentences; placeholders kept as they are")
    search_queries: list[str] = Field(default_factory=list, description="Up to 3 queries")


class FindingDraft(BaseModel):
    severity: Severity
    title: str
    explanation: str = Field(description="Every sentence ends with citations like [S1]")
    citations: list[str] = Field(default_factory=list, description='Source ids, like "S2"')
    evidence: str | None = Field(default=None, description="page N: 'quote from the document'")


class ReviewDraft(BaseModel):
    findings: list[FindingDraft] = Field(default_factory=list)


def get_classifier() -> Any:
    from taxlens.llm.providers import get_structured_model

    return get_structured_model(DocumentClassification)


def get_reviewer() -> Any:
    from taxlens.llm.providers import get_structured_model

    return get_structured_model(ReviewDraft)


def _parsed(value: Any, model: type[BaseModel]) -> Any:
    return value if isinstance(value, model) else model.model_validate(value)


def document_text(chunks: list[SearchHit]) -> str:
    """The chunks, in order, as ``[page N]`` sections, cut at ``MAX_DOCUMENT_CHARS``."""
    text = document_block([(c.metadata.get("page"), c.content) for c in chunks])
    if len(text) > MAX_DOCUMENT_CHARS:
        log.info("reviewing the first %d of %d characters", MAX_DOCUMENT_CHARS, len(text))
        text = text[:MAX_DOCUMENT_CHARS]
    return text


def find_provisions(queries: list[str]) -> list[SearchHit]:
    """The public corpus only: a review must not draw on another client's documents, or on
    the reviewed document itself."""
    store, seen, hits = qa.get_store(), set(), []
    for q in queries:
        for hit in store.hybrid_search(
            query_text=q,
            query_vector=qa.get_query_vector(q),
            workspace_ids=[PUBLIC_WORKSPACE_ID],
            k=PER_QUERY_K,
        ):
            if hit.chunk_id not in seen:
                seen.add(hit.chunk_id)
                hits.append(hit)
    return hits[:MAX_SOURCES]


def checked_findings(drafts: list[FindingDraft], n_sources: int) -> list[dict[str, Any]]:
    """Findings with only valid citations, most severe first, numbered F1, F2, ..."""
    kept = []
    for d in drafts:
        refs = {int(r) for r in _REF.findall(" ".join([*d.citations, d.explanation]))}
        refs = {r for r in refs if 1 <= r <= n_sources}
        if not refs:
            log.warning("dropped a finding with no valid citation (%s)", d.severity)
            continue
        kept.append((d, sorted(refs)))
    kept.sort(key=lambda item: SEVERITY_ORDER[item[0].severity])
    return [
        {
            "id": f"F{i}",
            "severity": d.severity,
            "title": d.title.strip(),
            "explanation": d.explanation.strip(),
            "citations": [f"S{r}" for r in refs],
            "evidence": d.evidence,
        }
        for i, (d, refs) in enumerate(kept, start=1)
    ]


def run(state: TaxLensState) -> dict[str, Any]:
    empty: dict[str, Any] = {"findings": [], "cited": [], "hits": []}
    document_id, workspace_id = state.get("document_id"), state.get("document_workspace_id")
    chunks: list[SearchHit] = []
    if document_id and workspace_id:
        chunks = qa.get_store().document_chunks(document_id=document_id, workspace_id=workspace_id)
    if len(chunks) < (expected := state.get("expected_chunks", 0)):
        raise DocumentIncompleteError(f"{len(chunks)} of {expected} chunks are visible")
    usable = [c for c in chunks if not c.metadata.get("suspicious")]
    if len(usable) < len(chunks):
        log.warning("left %d suspicious chunk(s) out of the review", len(chunks) - len(usable))
    if not usable:
        return {**empty, "answer": NO_DOCUMENT_TEXT, "document_type": "other", "summary": ""}

    document = document_text(usable)
    kind = _parsed(
        get_classifier().invoke(review_classify_prompt(document)), DocumentClassification
    )
    focus = state.get("masked_question") or None
    queries = [q for q in [focus, *kind.search_queries[:3]] if q and q.strip()]
    hits = find_provisions(queries or [kind.summary])
    out = {"document_type": kind.document_type, "summary": kind.summary, "answer": kind.summary}
    if not hits:
        return {**empty, **out}

    prompt = review_user_message(document, hits, focus)
    reply = get_reviewer().invoke([SystemMessage(REVIEW_SYSTEM), HumanMessage(prompt)])
    findings = checked_findings(_parsed(reply, ReviewDraft).findings, len(hits))
    cited = sorted({int(ref[1:]) for f in findings for ref in f["citations"]})
    return {**out, "hits": hits, "findings": findings, "cited": cited}
