# 5. API reference

FastAPI generates the OpenAPI spec automatically. In a running app it is at `/docs` (Swagger UI),
`/redoc` and `/openapi.json`. This page is the design contract to build against.

## 5.1 Conventions

| Item | Rule |
|------|------|
| Auth | `Authorization: Bearer <JWT>` on everything except `/health`, `/ready`, `/auth/token` |
| Workspace | `X-Workspace-Id: <uuid>` header. The caller must be a member, by the token's `ws` claim **and** the database (a removed member gets 403 at once). The public corpus is always searched in addition |
| Scopes | `ask`, `review`, `ingest`, `redact`, `admin` |
| IDs | UUIDv4 strings |
| Errors | `{"error": {"code": "string", "message": "string", "request_id": "string"}}` |
| Tracing | Every response has an `X-Request-Id` header, and AI responses include `trace_id` |
| Disclaimer | AI answers include `"disclaimer": "Informational only. Not legal or tax advice."` |

| Status | When |
|--------|------|
| 400 | Validation passed but the request makes no sense (e.g. an empty PDF); `invalid_grant` for a failed login |
| 401 | Missing, invalid or expired token, or the user was deleted or deactivated (`unauthorized` / `invalid_token`, with a `WWW-Authenticate: Bearer` header) |
| 403 | Missing scope (`insufficient_scope`), or not a member of the workspace (`forbidden`) |
| 413 | Upload larger than `MAX_UPLOAD_MB`. A body far over it is cut off while it arrives, before authentication |
| 415 | Not a PDF (checked by magic bytes, not just the extension) |
| 422 | Pydantic validation error (`validation_error`). The rejected input is never repeated, since it may hold PII |
| 429 | Over a rate limit (`rate_limited`); `Retry-After` says how many seconds to wait |
| 500 | A bug or an unexpected failure (`internal_error`). The `request_id` is in the server log |
| 503 | `llm_unavailable`: no LLM key, or Gemini and Groq both failed (a 429 from either counts); `search_unavailable`: Pinecone didn't answer; `queue_unavailable`. The first two carry `Retry-After: 30` |

Rate limits (moving window, `taxlens/api/ratelimit.py`): `/ask` 30 a minute and `/review` 10 a
minute per user, `/auth/token` 5 a minute per client address, right or wrong passwords alike.
Requests refused with 401, 403 or 422 don't count. The numbers are settings (`RATE_LIMIT_ASK`,
`RATE_LIMIT_REVIEW`, `RATE_LIMIT_LOGIN`).

## 5.2 `POST /auth/token`

OAuth2 password flow (form-encoded), so the Swagger "Authorize" button works.

```http
POST /auth/token
Content-Type: application/x-www-form-urlencoded

username=analyst@example.com&password=...&scope=ask review ingest
```

```json
{ "access_token": "eyJhbGciOi...", "token_type": "bearer", "expires_in": 3600, "scope": "ask ingest review" }
```

JWT claims: `sub` (user id), `scopes`, `ws` (list of workspace ids), `exp`, `iat`, `jti`.

- The token gets the requested scopes that the user has (`scope` in the response lists them). With
  no `scope` field it gets all of the user's scopes.
- A wrong email, a wrong password and an inactive account all return the same
  `400 {"error": {"code": "invalid_grant", "message": "Incorrect email or password", ...}}`.
- The claims are a snapshot. Every request re-reads the user: a scope removed since login, or a
  removed membership, is a 403 before the token expires.
- Create users with `scripts/create_user.py` ([Local setup](03-local-setup.md#36-daily-commands)).

## 5.3 `POST /ingest`. Scope: `ingest`

Upload a document. Indexing happens asynchronously.

```http
POST /ingest
X-Workspace-Id: 7d0c...
Content-Type: multipart/form-data

file=@notice_143_1.pdf
doc_type=client_doc            # act | rules | circular | notification | client_doc
title=AY 2024-25 intimation    # optional
```

`202 Accepted`

```json
{ "document_id": "b1f2...", "status": "queued", "duplicate": false }
```

Uploading the same file to the same workspace again returns the existing `document_id` with
`"duplicate": true`, because documents are deduplicated by sha256. A duplicate of a document that
`failed` is queued again. Other answers: `400 empty_file`, `413`, `415` (magic bytes, not the file
name), `400 bad_request` for a file name over 255 characters, `503 queue_unavailable` (the document
is marked `failed`, so uploading again retries). The PDF itself is opened by the worker only: one
that is password-protected or longer than `MAX_PDF_PAGES` (1500) is accepted, then ends `failed`
with the reason in `error`. The file name is used for nothing: not stored, not part of any path.
Only a user with the `admin` scope can add to the `public` workspace, and never a `client_doc`.
The text of every document in a client workspace is masked before it is chunked, whatever its
`doc_type`. Audited as `ingest`, with the file's sha256 as `request_hash`.

### `GET /documents/{document_id}`

Scope `ingest`, and `X-Workspace-Id` is required. A document of another workspace is a 404.
Audited as `read_document`. The title is not returned: it may hold personal data.

```json
{
  "document_id": "b1f2...",
  "status": "indexed",            // queued | processing | indexed | failed | needs_ocr
  "doc_type": "client_doc",
  "chunk_count": 37,
  "pii_entities_masked": 12,
  "suspicious_chunks": 0,
  "error": null,
  "created_at": "2026-11-02T09:15:00Z",
  "updated_at": "2026-11-02T09:16:12Z"
}
```

### `DELETE /documents/{document_id}`

Scope `ingest`, and `X-Workspace-Id` is required. `204 No Content` once the document is gone from
all three places, in this order: its chunks (by the id prefix `{document_id}#`, in this
workspace's namespace only), its blob, then its repository item. If a step fails, the item is
still there and the delete can be retried. A document that isn't in this workspace, including one
in someone else's, is a 404. The deletion is audited as `delete_document` with the document id;
audit rows themselves are never deleted. A document deleted while the worker is indexing it gets
no chunks: the worker checks before and after its upsert.

## 5.4 `POST /ask`. Scope: `ask`

`X-Workspace-Id` is optional here: without it only the public corpus is searched; with it, the
caller's workspace is searched too (403 if they are not a member). Retrieval reaches exactly those
namespaces (`ws-<id>` and `public`), and each citation's `workspace_id` says which one the source
came from.

```json
{
  "question": "What is the TDS rate on professional fees and from what threshold?",
  "filters": {
    "doc_types": ["act", "circular"],
    "act": "Income-tax Act, 2025",
    "issued_after": "2024-04-01"
  },
  "top_k": 8
}
```

`200 OK`

```json
{
  "answer": "Under section 194J of the Income-tax Act, 1961, ... [S1] ... [S3]",
  "route": "qa",
  "citations": [
    {
      "ref": "S1",
      "chunk_id": "5a9e...",
      "title": "Income-tax Act, 1961 — s. 194J",
      "doc_type": "act",
      "section": "194J",
      "page": 412,
      "issued_on": null,
      "source_url": "https://...",
      "workspace_id": "public"
    }
  ],
  "found": true,
  "disclaimer": "Informational only. Not legal or tax advice.",
  "trace_id": "a3c1...",
  "prompt_version": "qa-v2",
  "model": "gemini-3.5-flash-lite"
}
```

When nothing relevant is found: `"found": false`, the answer is the fixed NOT_FOUND string, and
`citations` is `[]`.

For `route: "calc"` the response includes a `calculation` object (the `TaxResult` from the
calculator), so the client can show the slab breakdown.

## 5.5 `POST /review`. Scope: `review`

Review a client document that was already ingested. `X-Workspace-Id` is required; the document
must be in that workspace (404) and `indexed` (409 `not_indexed`;
with `Retry-After: 5` when it was indexed moments ago and Pinecone doesn't show every chunk yet, as
a review of half a document would be misleading). The provisions come from the
`public` corpus only. A `focus` is masked and screened like an `/ask` question: an injection is
`400 refused`, audited as `refused_injection`. Findings that cite no retrieved source are dropped.
(Uploading inline is not built yet: upload with `POST /ingest` first.)

```json
{
  "document_id": "b1f2...",
  "focus": "Check whether the TDS deducted matches the applicable rate"   // optional
}
```

`200 OK`

```json
{
  "document_id": "b1f2...",
  "document_type": "tds_certificate",   // tds_certificate | income_tax_notice | gst_notice |
                                        // invoice | agreement | tax_return | other
  "summary": "Form 16A issued by Synthetic Consultants LLP for <PERSON_1> (PAN <IN_PAN_1>) ...",
  "findings": [
    {
      "id": "F1",
      "severity": "high",                       // high | medium | low | info
      "title": "TDS deducted at 2% where 10% appears applicable",
      "explanation": "The payment is described as professional fees ... [S2]",
      "citations": ["S2"],
      "evidence": "page 1: 'Nature of payment: Professional fees'"
    }
  ],
  "citations": [ { "ref": "S2", "title": "Income-tax Act, 1961 — s. 194J", "...": "..." } ],
  "pii_masked": true,
  "disclaimer": "Informational only. Not legal or tax advice.",
  "trace_id": "...",
  "prompt_version": "review-v1",
  "model": "gemini-3.5-flash-lite"
}
```

The review output stays **masked**: placeholders are not reversed. That makes it safe to share
or store. Planned: a user with the `admin` scope can request `?unmask=true`, logged in the audit
log as `unmask`. It is not built yet: the placeholder mapping is dropped at ingest, so unmasking
needs the document re-masked from its blob.

## 5.6 `POST /redact`. Scope: `redact`

Masks text without any LLM call. It is useful on its own and makes PII handling easy to demo.

```json
{ "text": "Mr Ravi Kumar, PAN ABCPK1234F, Aadhaar 2345 6789 0123, ph +91 99999 00000", "mode": "placeholder" }
```

`mode`: `placeholder` (`<IN_PAN_1>`), `mask` (`ABCPK****F`), or `remove`.

```json
{
  "redacted_text": "Mr <PERSON_1>, PAN <IN_PAN_1>, Aadhaar <IN_AADHAAR_1>, ph <PHONE_NUMBER_1>",
  "entities": [
    { "type": "PERSON", "start": 3, "end": 13, "score": 0.85 },
    { "type": "IN_PAN", "start": 19, "end": 29, "score": 0.95 }
  ]
}
```

The response **never** contains the original values. The service doesn't store the request text,
and the audit log keeps only a hash of it. `start` / `end` are positions in the request text.

## 5.7 Health

| Endpoint | Returns |
|----------|---------|
| `GET /health` | `{"status": "ok"}`. The process is alive (liveness probe) |
| `GET /ready` | Checks the repository (SQLite / Cosmos), Pinecone (`describe_index_stats`), the Blob container, and that the dense + sparse models are loaded (the first call loads them). `{"status": "ready", "checks": {"repository": "ok", ...}, "failing": []}`, or 503 with `status` `not_ready` and the failing checks (`failed` / `timeout`; the reasons are only logged). Results are cached 30 s, failures 5 s (readiness probe) |

## 5.8 Pydantic schemas (starting point)

```python
# taxlens/api/schemas.py
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field

class AskFilters(BaseModel):
    doc_types: list[Literal["act", "rules", "circular", "notification", "client_doc"]] | None = None
    act: str | None = None
    issued_after: date | None = None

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

class AskResponse(BaseModel):
    answer: str
    route: Literal["qa", "calc", "refuse"]
    citations: list[CitationOut]
    found: bool
    disclaimer: str = "Informational only. Not legal or tax advice."
    trace_id: str | None = None
    prompt_version: str
    model: str
    calculation: dict | None = None

class RedactRequest(BaseModel):
    text: str = Field(max_length=100_000)
    mode: Literal["placeholder", "mask", "remove"] = "placeholder"
```

## 5.9 `GET /admin/audit`. Scope: `admin`

`GET /admin/audit?workspace_id=<id>&limit=100` lists one workspace's audit log, newest first
(`limit` 1–500). No membership is needed: this is the one deliberate cross-tenant read, one
partition per call. `workspace_id=_system` lists logins, failed logins, redactions and
calculations. A user
without the `admin` scope gets 403, and reading is itself audited as `read_audit`.

```json
{
  "workspace_id": "3f0c...",
  "events": [
    {
      "id": "9b1e...",
      "at": "2026-12-03T09:15:03Z",
      "workspace_id": "3f0c...",
      "user_id": "c2d4...",
      "action": "ask",
      "outcome": "ok",
      "resource_id": null,
      "request_hash": "5d41...",
      "route": "qa",
      "model": "gemini-3.5-flash-lite",
      "prompt_version": "qa-v2",
      "prompt_tokens": 1840,
      "completion_tokens": 212,
      "latency_ms": 2310,
      "trace_id": "a3c1...",
      "pii_entity_counts": { "IN_PAN": 1 }
    }
  ]
}
```

Rows never hold request text: `request_hash` is the sha256 of the masked text. See
[Security § 7.6](07-security-compliance.md#76-audit-log).

## 5.10 `POST /calculate`. Scope: `ask`

The tax calculator without the LLM, for callers that already have the figures (the MCP server's
`compute_income_tax` uses it). Only `gross_income` is required; the other values below are the
defaults, except `deductions`, which only the old regime uses.

```json
{
  "gross_income": 1400000,
  "regime": "new",            // new | old
  "tax_year": "2025-26",
  "is_salaried": true,
  "deductions": { "80C": 150000 }
}
```

`200 OK`

```json
{
  "tax_year": "2025-26",
  "regime": "new",
  "gross_income": 1400000,
  "standard_deduction": 75000,
  "deductions": 0,
  "taxable_income": 1325000,
  "tax_before_rebate": 78750,
  "rebate": 0,
  "cess": 3150,
  "total_tax": 81900,
  "rules_source": "Finance Act, 2025",
  "breakdown": [ { "lower": 0, "upper": 400000, "rate": 0.0, "tax": 0 }, "..." ],
  "basis": "Slab rates and rebate per the Finance Act, 2025, for a resident individual below 60. Surcharge ...",
  "disclaimer": "Informational only. Not legal or tax advice."
}
```

Show `basis` with the figures: it says what they leave out (surcharge above ₹50 lakh, capital
gains). `422 unsupported_tax_year` names the years that have rules. Amounts over ₹10¹² are a 422
`validation_error`. Audited as `calculate` under `_system`, without a `request_hash`: a few round
numbers could be guessed back from it.
