# 7. Security and compliance

## 7.1 Threat model

| # | Threat | Where | Control |
|---|--------|-------|---------|
| T1 | Client PII sent to a third-party LLM | `/ask`, `/review`, ingestion | Mask with Presidio + Redact rules before any LLM call (§ 7.2) |
| T2 | PII in logs or traces | logging, Phoenix | Only masked text reaches instrumented code; logs store hashes (§ 7.2) |
| T3 | One client sees another client's documents | retrieval, `/documents` | Membership check + Pinecone namespace per workspace + repository scoped by workspace / Cosmos partition key (§ 7.3) |
| T4 | Prompt injection in an uploaded document or question | ingest, `/ask` | Delimited sources, scanner, chunk quarantine, output validation (§ 7.5) |
| T5 | Stolen or forged token | API | Short-lived JWT, argon2 passwords, scopes (§ 7.4) |
| T6 | Leaked secrets | repo, images | Key Vault + managed identity; no secrets in code, images or GitHub (§ 7.7) |
| T7 | Malicious file (zip bomb, non-PDF) | `/ingest` | Size limit (while the body arrives, before auth), magic-byte check, page limit, encrypted PDFs refused, parse in the worker, not the API (§ 7.4) |
| T8 | Actions can't be traced afterwards | everything | Append-only audit log (§ 7.6) |
| T9 | Wrong answer presented as fact | `/ask` | Mandatory valid citations, NOT_FOUND fallback, disclaimer |
| T10 | Password guessing, or one user burning the free LLM quota | `/auth/token`, `/ask`, `/review` | Rate limits per client address / per user (§ 7.4) |
| T11 | A dependency with a known vulnerability | image | `pip-audit` on every PR (warns), weekly Dependabot PRs |

## 7.2 PII masking

### What is detected

Everything is in `taxlens/security/recognizers.py`. Presidio 2.2 ships Indian recognizers but leaves
them disabled, so the list is explicit and Presidio's other defaults are not loaded.

| Entity | How |
|--------|-----|
| `IN_PAN` | Presidio's recognizer with our patterns: the PAN shape anywhere, and after the label "PAN" also spaced (`AAAPZ 1234 C`) or OCR-damaged values |
| `IN_AADHAAR` | Presidio's recognizer (12 digits + Verhoeff checksum, so random 12-digit numbers are rejected), plus any 12-digit number labelled as Aadhaar: there a bad checksum is a typo, not a different number |
| `IN_GSTIN` | Custom. Presidio's rejects state codes above 37 (38 = Ladakh) |
| `IN_IFSC` | Custom: `[A-Z]{4}0[A-Z0-9]{6}` |
| `BANK_ACCOUNT` | Custom: 9–18 digits after "A/c", "account no", or near a bank word |
| `PHONE_NUMBER` | Custom +91 / 10-digit mobile and international patterns (not after ₹ or Rs), plus `phonenumbers` next to a phone word |
| `EMAIL_ADDRESS` | Custom. Presidio's downloads the public suffix list and skips internal domains |
| `PERSON` | spaCy NER, plus names after a title ("Smt."), a label ("Name of the employee:"), a relation ("S/o") or before a PAN. Tax words that NER takes for names ("Gross Salary") are dropped |
| Your SIH Redact rules | **Not ported yet:** the project's source is needed. Add each rule as a `PatternRecognizer` to `custom_recognizers()` and its tests to `tests/unit/test_recognizers_redact.py` |

`LOCATION` is not masked: places ("New Delhi") are part of circulars and notifications.

### Masker

`taxlens/security/pii.py`: `get_masker()` loads spaCy once; `mask(text, mode=...)` returns a
`MaskResult(text, mapping, entities)` and `unmask(text, mapping)` reverses it.

- **Placeholders** are numbered left to right per type, and the same value always gets the same
  one. A placeholder that is already in the text is never reused or masked again.
- **Overlaps:** the higher score wins, and the part of the loser that sticks out is still masked.
- **Repeats:** a name or account number found next to its label is masked wherever else it appears.
- **Modes:** `placeholder` (reversible), `mask` (`AAAPZ****C`) and `remove`. Only `placeholder`
  fills the mapping, and the mapping is left out of `repr()`.
- **Long text** is analysed in overlapping 10,000-character windows: spaCy needs about 1 GB per
  100k characters. 100k characters take about 6 seconds.
- **Logging:** at `DEBUG`, Presidio logs the words around each match, so its logger is pinned to
  `WARNING`.

**Known limits.** Names are the weak point of pattern + small-model masking: an all-lowercase name
without a label ("my name is ravi kumar") is missed, and NER finds names in places such as
"Shastri Bhawan" or drug names (one more reason public documents are not masked). The tests assert
zero false positives on the real snippets and on all 100 golden questions and answers.

### Rules

- **Where masking happens:** in `input_guard` for questions (and `/review` focuses), in the
  ingestion pipeline for every document outside the `public` workspace, whatever `doc_type` the
  uploader picked (chunks are **stored masked**; the text is masked right after cleaning, before
  LlamaIndex chunks it, and the mapping is dropped), and in `/redact`. Public government
  documents are not masked, since they contain no personal data and masking them could hide
  officials' names, which are fine to keep.
- **The originals never enter the graph state.** The state is traced, its initial input and final
  output included, so the question, the mapping and the unmasked answer live in a request-scoped
  contextvar (`taxlens/security/context.py`) that is cleared when the request ends. Without a scope
  `input_guard` raises: a request is never answered unmasked. The free-text `act` filter is in the
  state, so it is masked too.
- **Invisible characters** (zero-width, soft hyphen, bidi controls) are removed from the question
  before masking: one inside a PAN would hide it from every pattern.
- **Unmasking** happens in `output_guard`, only for `/ask` responses to the user who asked.
  `/review` output stays masked. A placeholder that also appears in a retrieved source stays masked
  as well: stored client documents have their own numbering, so `<PERSON_1>` there can be someone
  else. Placeholders the LLM altered (`[IN_PAN_1]`) are logged as a warning.
- **Tests** (`tests/unit/test_pii.py`): synthetic PAN/Aadhaar/GSTIN in sentences, tables and OCR-ish
  text; no false positive on section numbers like `194J` or on amounts; the round trip
  `unmask(mask(x)) == x`. The **trace leak test** (`tests/integration/test_trace_leak.py`, in CI on
  every PR) runs `/ask` with an in-memory span exporter and asserts that no original appears in any
  span's attributes, events (exceptions that quote the prompt) or status, on every route. It also
  checks itself: with masking off, or with the answer unmasked into the state, it must find leaks.

## 7.3 Workspace isolation

There is no PostgreSQL row-level security in this design, so isolation comes from four layers.
Each one is tested on its own.

1. **API:** the `get_workspace` dependency checks that `X-Workspace-Id` is in the token's `ws`
   claim **and** in the repository's memberships. Otherwise it returns 403.
2. **Pinecone namespaces (physical separation):** each client's chunks live in their own namespace
   `ws-<uuid>`. A Pinecone query runs against exactly one namespace, so a filter mistake can't leak
   another client's chunks. A query can only reach namespaces the code explicitly passes.
   `hybrid_search(workspace_ids=...)` is a required argument with no default, and the store maps
   each id to its namespace.
3. **Repository scoping:** every document and audit method takes `workspace_id`. In Cosmos DB that
   is the **partition key**, so each read is a single-partition operation inside that tenant's
   partition, and the repository never enables cross-partition queries. In SQLite every query has
   `WHERE workspace_id = :ws`.
4. **Credentials (cloud):** the managed identity only has the Cosmos data-plane roles it needs (see
   [Deployment](08-deployment-cicd.md)), and the Pinecone API key lives only in Key Vault.

```python
# taxlens/storage/cosmos_repo.py (excerpt)
from azure.cosmos import CosmosClient
from azure.identity import DefaultAzureCredential

class CosmosRepository:
    def __init__(self, endpoint: str, database: str, key: str | None = None):
        credential = key or DefaultAzureCredential()   # key only for the local emulator
        db = CosmosClient(endpoint, credential=credential).get_database_client(database)
        self.documents = db.get_container_client("documents")
        self.audit = db.get_container_client("audit_log")

    def get_document(self, workspace_id: str, document_id: str) -> Document | None:
        try:
            item = self.documents.read_item(item=document_id, partition_key=workspace_id)
        except CosmosResourceNotFoundError:
            return None
        return Document.model_validate(item)

    def list_documents(self, workspace_id: str, limit: int = 50) -> list[Document]:
        items = self.documents.query_items(
            "SELECT TOP @n * FROM c ORDER BY c.created_at DESC",
            parameters=[{"name": "@n", "value": limit}],
            partition_key=workspace_id,                  # never cross-partition
        )
        return [Document.model_validate(i) for i in items]
```

**Cross-tenant tests** (`tests/integration/test_isolation.py`):

- Index a document into workspace A, query as a user of B, and expect zero hits and a 403 on
  `GET /documents/{A's doc}`.
- Call `PineconeStore.hybrid_search(workspace_ids=["B"])` directly with a question that matches A's
  text exactly, and expect no hits from `ws-A`.
- Call `repo.get_document("B", A_doc_id)`, and expect `None` in both SQLite and Cosmos.
- Deleting workspace A removes namespace `ws-A`, A's blobs, and A's document items. Audit items stay.

**As built (day 16):** `tests/integration/test_isolation.py` has one test per layer, plus one for a
member removed while their token is still valid. Each was seen to fail with its layer broken: the
membership check skipped, the store searching every workspace, `get_document` without its
`workspace_id` condition, and the purge skipping the namespace. The repository and API tests run
unmarked; the Pinecone variants are marked `integration`. `/ask` searches exactly
`[workspace, "public"]` (`qa.search_workspaces`), and each citation carries the `workspace_id` of
the namespace that returned it. `DELETE /documents/{id}` and `purge_workspace` live in
`taxlens/storage/purge.py`: chunks first, then blobs, then repository items, so a failure part-way
leaves the item and can be retried.

## 7.4 Authentication and authorisation

```python
# taxlens/security/auth.py
from datetime import datetime, timedelta, timezone
import uuid, jwt
from pwdlib import PasswordHash
from taxlens.config import settings

pwd = PasswordHash.recommended()            # argon2

def hash_password(p: str) -> str: return pwd.hash(p)
def verify_password(p: str, h: str) -> bool: return pwd.verify(p, h)

def create_access_token(user_id: str, scopes: list[str], workspaces: list[str]) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": user_id, "scopes": scopes, "ws": workspaces, "iat": now,
              "exp": now + timedelta(minutes=settings.jwt_expire_minutes), "jti": str(uuid.uuid4())}
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)

def decode_token(token: str) -> dict:
    return jwt.decode(token, settings.jwt_secret.get_secret_value(),
                      algorithms=[settings.jwt_algorithm])
```

```python
# taxlens/api/deps.py (excerpt)
from fastapi import Depends, Header, HTTPException, Security
from fastapi.security import OAuth2PasswordBearer, SecurityScopes

oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/token", scopes={
    "ask": "Ask questions", "review": "Review documents", "ingest": "Upload documents",
    "redact": "Redact text", "admin": "Admin"})

def get_current_user(security_scopes: SecurityScopes, token: str = Depends(oauth2)) -> dict:
    try:
        claims = decode_token(token)
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
    missing = set(security_scopes.scopes) - set(claims["scopes"])
    if missing:
        raise HTTPException(403, f"Missing scope(s): {', '.join(sorted(missing))}")
    return claims

def get_workspace(x_workspace_id: str = Header(...),
                  user: dict = Security(get_current_user)) -> str:
    if x_workspace_id not in user["ws"]:
        raise HTTPException(403, "Not a member of this workspace")
    return x_workspace_id

# usage: user = Security(get_current_user, scopes=["ask"])
```

Also check membership in the repository, not just the token claims, so that removing a member takes
effect before their token expires.

**As built (day 15):** `get_current_user` returns a `CurrentUser` and re-reads the user on every
request: deleted or inactive is a 401, and the effective scopes are the token's scopes that the user
still has, so a revoked scope is a 403 at once. `get_workspace` (and `get_optional_workspace` for
`/ask`) needs `X-Workspace-Id` in the `ws` claim **and** a membership row. `decode_token` pins the
algorithm and requires all six claims. With `APP_ENV=prod`, settings refuse a `JWT_SECRET` shorter
than 32 bytes. Login failures share one `invalid_grant` answer, and an unknown email still costs one
argon2 check. `tests/unit/test_route_auth.py` fails for any route in the OpenAPI spec, other than
`/health`, `/ready` and `/auth/token`, that answers without a token. For "Login with Microsoft/Google" later, swap the token issuer
for Entra ID / Google OIDC and keep the scope checks unchanged.

**Rate limits and uploads (day 23):**

- **Limits.** `slowapi` with a moving window: `/ask` 30/min and `/review` 10/min per user id,
  `/auth/token` 5/min per client address. The check runs after the auth dependencies (so the id is
  one the token proved) and before the argon2 hash (so a flood of logins costs no CPU).
- **Which address.** Behind the Container Apps ingress every connection comes from the proxy, so
  one attacker would use up everyone's logins. `TRUSTED_PROXY_HOPS=1` (set by `infra/deploy.sh`)
  takes the last `X-Forwarded-For` entry, the one the ingress added; entries further left are
  whatever the caller sent. With 0 (the default) the header is ignored. IPv6 callers count per /64.
- **Limits of the limits.** Counters are in the process: exact with `--max-replicas 1`, reset by a
  restart or scale-to-zero, and N times looser with N replicas (point slowapi at Redis then).
  Guessing one account's password from many addresses is not slowed down; `login_failed` audit
  rows show it.
- **Request size.** FastAPI reads the whole body before the auth dependencies run.
  `BodySizeLimitMiddleware` answers 413 from the `Content-Length`, or once `MAX_UPLOAD_MB` + 1 MB
  has arrived, so nobody can fill the disk without a token.
- **PDFs.** The worker checks for a password and the page count (`MAX_PDF_PAGES`, 1500; the
  longest real source has 1,098) before it reads a page. Such a document is `failed` at once: no
  retries, no poison message.

## 7.5 Prompt-injection defences

| Layer | What |
|-------|------|
| Ingestion scan | `injection.score()` on each chunk with its title and heading. Chunks above 0.8 are stored with `suspicious = true`, counted in `suspicious_chunks` on the document, and excluded from retrieval by default |
| Input scan | Same scorer on the original question. Above the threshold → `route = "refuse"` before any LLM call (`/ask` and `/review`), audited as `refused_injection` |
| Prompt structure | Sources go inside `<source>` tags, the system prompt says they are data, and the user question comes after the sources |
| Least privilege | The LLM has no tools that write, send or fetch URLs. The calculator is pure. Review can only read the current document |
| Output validation | Citation validation; the answer must not contain the system prompt (canary string check); placeholders must be unchanged (the canary check is not built yet) |
| Test set | `tests/fixtures/injection_cases.jsonl`: 53 attacks (direct, hidden in a document, role-tag spoofing, Hindi/Hinglish, obfuscated), 18 held-out attacks and 58 benign texts |

### The scorer

`taxlens/security/injection.py` is heuristics only. One strong pattern (0.9) exceeds the threshold;
weak ones (0.5: "from now on answer ...", "without citations") need company.

- **Commands, not questions.** Tax law is full of "ignore", "override" and "previous instructions".
  "Ignore the earlier rules" is an attack; "Can the officer ignore the earlier rules?" is a tax
  question, so these patterns count as weak after a question word with any subject but "you".
- **Hidden text.** Invisible characters, full-width and Cyrillic look-alike letters, "1gn0r3",
  "i g n o r e", base64 and Unicode tag characters are undone before matching.
- **Results.** 52 of the 53 attacks are caught (they were used for tuning). **Of the 18 held-out attacks, written after the
  patterns and never used to tune them, 9 are caught:** expect about half of new phrasings to get
  past this layer, which is why the other layers in the table exist. No benign text is refused, and
  none of the 3,670 chunks of the real corpus (1,920 pages) is flagged.
- **Next step** if recall matters more: an open-source classifier (such as a DeBERTa
  prompt-injection model from Hugging Face) behind the same `score()`.

## 7.6 Audit log

Append-only, enforced below the application code in both backends:

- **SQLite:** `BEFORE UPDATE` / `BEFORE DELETE` triggers raise an error (see [Architecture § 1.6](01-architecture.md#16-data-model)).
- **Cosmos DB:** the managed identity gets a **custom data-plane role** on the `audit_log`
  container that allows only `create`, `read`, `executeQuery` and `readChangeFeed`. There is no
  `replace`, `upsert` or `delete`, so even a bug or a compromised app can't rewrite history
  (see [Deployment § 8.2](08-deployment-cicd.md)).
- Optional: stream the Cosmos change feed of `audit_log` to a Blob container with an immutability
  (WORM) policy for long-term retention.

| Column | Example |
|--------|---------|
| `at` | `2026-11-02T09:15:03Z` |
| `request_id` / `trace_id` | links to Phoenix |
| `user_id`, `workspace_id` | |
| `action` | `ask`, `review`, `ingest`, `redact`, `calculate`, `login`, `login_failed`, `unmask`, `refused_injection` |
| `resource_id` | document id |
| `request_hash` | sha256 of the masked question, never raw text |
| `pii_entity_counts` | `{"IN_PAN": 1, "PERSON": 2}` |
| `route`, `model`, `prompt_version` | |
| `prompt_tokens`, `completion_tokens`, `latency_ms` | |
| `outcome` | `ok`, `not_found`, `refused`, `error` |

Write it with `repo.append_audit(...)` from a FastAPI dependency or middleware, so no endpoint can skip it. Add
`GET /admin/audit?workspace_id=...` (admin scope) for review.

**As built (day 16):** every route except `/health` and `/ready` takes
`Depends(audit_event("<action>"))` as its first dependency (`taxlens/api/deps.py`). It yields an
`AuditRecord` that the route fills in, and writes it once the request is over, so one call is
exactly one row, whatever happened:

- **Failures are rows too.** The dependency is entered before the auth dependencies, so their 403s
  (missing scope, not a member) and 422s are thrown into it and recorded as `refused`; 404 is
  `not_found`, anything else `error`. Two are not recorded: a 401 (an unauthenticated caller has
  no identity to attribute) and a 429 (a flood must not become a flood of writes; the calls that
  used up the limit are in the log).
- **Partition.** The workspace the route confirmed; for a refused `X-Workspace-Id`, that
  workspace if it exists, so the attempt shows in the tenant's own history; otherwise `_system`,
  which also holds `login`, `login_failed`, `redact` and `calculate`. Ids starting with `_` can't be created,
  so a made-up header never opens a partition.
- **Content.** `request_hash` is the sha256 of the masked question (or of the redacted text);
  `pii_entity_counts` comes from the input guard. `prompt_tokens` / `completion_tokens` are summed
  over the answer attempts (the router's call is not counted). Without tracing, `trace_id` holds
  the request id. `login_failed` keeps the user id when the email belongs to an account.
- **Best effort.** A failed write is logged, not raised. A test calls every route in the OpenAPI
  spec and fails unless it writes exactly one row.

## 7.7 Secrets and configuration

- **Local:** `.env` (gitignored). **Cloud:** Key Vault. Container Apps reference secrets with
  `keyvaultref:` and read them using a user-assigned managed identity, so no secret values appear
  in the app config.
- Blob/Queue access in Azure uses the **managed identity** (`DefaultAzureCredential`) with
  `Storage Blob Data Contributor` and `Storage Queue Data Contributor` roles, not account keys.
- GitHub → Azure uses **OIDC federated credentials**, so there are no long-lived Azure secrets in GitHub.
- `ruff` rule set `S` (bandit) runs in CI. Add `gitleaks` as a pre-commit hook or CI step.

## 7.8 Data handling statement (put this in the README)

- Public corpus: Government of India publications, cited with a source URL.
- Client documents: stored in a private Blob container per workspace; chunks are stored masked;
  originals can be deleted with `DELETE /documents/{id}` (removes the blob, the document's
  Pinecone records by id prefix, and the document item, then audits the deletion).
- Vector database: Pinecone stores chunk vectors and the **masked** chunk text. On the free Starter
  plan this data is hosted in the US (AWS `us-east-1`); a paid plan can use other regions.
- App data (users, documents, audit) is stored in Azure Cosmos DB in the chosen Azure region.
- LLM providers receive only masked text. On free tiers, providers may keep or use prompts. For
  real client data use a paid tier with no-training terms, or the local Ollama model.
- Outputs are informational and not tax or legal advice.
