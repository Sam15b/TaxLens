"""Request and response models (docs/05-api-reference.md § 5.8)."""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from taxlens.agent.prompts import DISCLAIMER
from taxlens.retrieval.base import SearchFilters
from taxlens.storage.models import DocStatus
from taxlens.tools.tax_calculator import TaxInput

DocTypeIn = Literal["act", "rules", "circular", "notification", "client_doc"]


class AskFilters(BaseModel):
    doc_types: list[DocTypeIn] | None = None
    act: str | None = None
    issued_after: date | None = None

    def to_search_filters(self) -> SearchFilters:
        return SearchFilters(doc_types=self.doc_types, act=self.act, issued_after=self.issued_after)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    filters: AskFilters | None = None
    top_k: int = Field(default=8, ge=1, le=20)


class CitationOut(BaseModel):
    ref: str
    chunk_id: str
    title: str
    doc_type: str
    section: str | None = None
    page: int | None = None
    issued_on: date | None = None
    source_url: str | None = None
    workspace_id: str = "public"
    """Where the source came from: ``public`` or the caller's own workspace."""


class SlabRowOut(BaseModel):
    lower: int
    upper: int
    rate: float  # 0.15 = 15%
    tax: int


class TaxResultOut(BaseModel):
    """The calculator's result, in whole rupees (amounts are already rounded)."""

    tax_year: str
    regime: Literal["new", "old"]
    gross_income: int
    standard_deduction: int
    deductions: int
    taxable_income: int
    tax_before_rebate: int
    rebate: int
    cess: int
    total_tax: int
    rules_source: str
    breakdown: list[SlabRowOut]


class AskResponse(BaseModel):
    answer: str
    route: Literal["qa", "calc", "refuse"]
    citations: list[CitationOut]
    found: bool
    disclaimer: str = DISCLAIMER
    trace_id: str | None = None
    prompt_version: str
    model: str
    calculation: TaxResultOut | None = None  # route "calc" only


MAX_AMOUNT = 10**12  # rupees; far above any income, and well within Decimal's precision


class CalculateRequest(TaxInput):
    """The calculator's own input, with an upper bound on the amounts."""

    gross_income: Decimal = Field(
        ge=0, le=MAX_AMOUNT, description="Total annual income in rupees, before deductions"
    )

    @field_validator("deductions")
    @classmethod
    def _bounded(cls, value: dict[str, Decimal]) -> dict[str, Decimal]:
        if any(abs(amount) > MAX_AMOUNT for amount in value.values()):
            raise ValueError(f"each deduction must be at most {MAX_AMOUNT}")
        return value


class CalculateResponse(TaxResultOut):
    basis: str
    """The rules used and what they leave out (surcharge, capital gains)."""
    disclaimer: str = DISCLAIMER


class RedactRequest(BaseModel):
    text: str = Field(max_length=100_000)
    mode: Literal["placeholder", "mask", "remove"] = "placeholder"


class EntityOut(BaseModel):
    """Where a value was found in the request text. Never the value itself."""

    type: str
    start: int
    end: int
    score: float


class RedactResponse(BaseModel):
    redacted_text: str
    entities: list[EntityOut]


class TokenResponse(BaseModel):
    """OAuth2 token response (RFC 6749 § 5.1). ``scope`` lists the scopes actually granted."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - the OAuth2 token type, not a secret
    expires_in: int  # seconds
    scope: str  # space-separated


class AuditEventOut(BaseModel):
    """One audit row: hashes, counts and timings, never request text."""

    id: str
    at: datetime
    workspace_id: str
    user_id: str | None = None
    action: str
    outcome: str
    resource_id: str | None = None
    request_hash: str | None = None
    route: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int | None = None
    trace_id: str | None = None
    pii_entity_counts: dict[str, int] = Field(default_factory=dict)


class AuditListResponse(BaseModel):
    workspace_id: str
    events: list[AuditEventOut]  # newest first


class ReviewRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=64)
    focus: str | None = Field(default=None, min_length=3, max_length=1000)
    """What to check, like a question. Masked and screened for prompt injection like one."""


class FindingOut(BaseModel):
    id: str  # "F1"
    severity: Literal["high", "medium", "low", "info"]
    title: str
    explanation: str
    citations: list[str]  # refs into ``citations``: ["S2"]
    evidence: str | None = None


class ReviewResponse(BaseModel):
    """Stays masked: placeholders like <IN_PAN_1> are not reversed, so it is safe to store."""

    document_id: str
    document_type: str
    summary: str
    findings: list[FindingOut]  # most severe first
    citations: list[CitationOut]
    pii_masked: bool = True
    disclaimer: str = DISCLAIMER
    trace_id: str | None = None
    prompt_version: str
    model: str


class IngestResponse(BaseModel):
    document_id: str
    status: DocStatus
    duplicate: bool
    """True when this workspace already had the same file (by sha256): nothing new was queued."""


class DocumentOut(BaseModel):
    """A document's indexing status. No title and no text: those may hold personal data."""

    document_id: str
    status: DocStatus
    doc_type: DocTypeIn
    chunk_count: int
    pii_entities_masked: int
    suspicious_chunks: int
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
