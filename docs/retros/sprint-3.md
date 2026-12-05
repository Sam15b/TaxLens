# Sprint 3 review and retro: security, review, Docker

**Dates:** 2026-11-30 → 2026-12-05 · **Goal:** client documents can be uploaded, indexed and
reviewed safely: personal data is masked before any LLM or trace sees it, every route is
authenticated and audited, tenants are isolated, and `docker compose up` runs the whole stack.

## What shipped

| Day | Area | Delivered |
|----:|------|-----------|
| 13 | PII | Presidio with Indian recognizers (PAN, Aadhaar (checksum-validated), GSTIN, IFSC, bank account, phone, email, names), reversible placeholders, `POST /redact` |
| 14 | Guards | Every question masked before the LLM and unmasked only in the answer; a trace-leak test; prompt-injection refusal; suspicious chunks flagged at ingest and kept out of retrieval |
| 15 | Auth | argon2 users, OAuth2 password login, JWTs with scopes and workspaces, membership re-checked against the repository on each request |
| 16 | Isolation + audit | A Pinecone namespace per workspace, repository calls scoped by workspace, an append-only audit row per API call, admin audit listing, document delete everywhere |
| 17 | Upload path | Blob + queue clients (Azurite tested), `POST /ingest`, `GET /documents/{id}`, the indexing worker (`--loop` / `--once`, poison queue), client text masked before chunking, `POST /review` |
| 18 | Ops | Image with baked models and a non-root user, compose with migrations and health checks, `CosmosRepository` on the shared contract tests, CI jobs for the image and the Cosmos emulator, the smoke script |

## Security summary

| What is masked or enforced | Where | How it's tested |
|---|---|---|
| PAN, Aadhaar, GSTIN, IFSC, bank account, phone, email, person names → `<IN_PAN_1>`-style placeholders | `POST /redact`; every `/ask` question and `/review` focus in `input_guard`, before the LLM; every client document's text in the worker, **before chunking** (so Pinecone and Blob-derived chunks only hold placeholders) | `tests/unit/test_pii.py`, `test_recognizers.py` (synthetic data, checksums); `tests/integration/test_trace_leak.py` runs the real app with real instrumentation and scans every exported span for the originals; `test_worker_trace_leak.py` does the same for the worker's spans **and** the stored chunks, and has a negative test that finds the leak when masking is off |
| Prompt injection | Questions refused in `input_guard`; suspicious chunks flagged at ingest and excluded from retrieval | `test_injection.py` (scorer checked on held-out cases), `test_guards.py`, trace-leak refusal case |
| Authentication + scopes | Every route: `Security(get_current_user, scopes=[...])` | `test_route_auth.py` enumerates the OpenAPI paths and fails if a route has no scope |
| Tenant isolation | API membership check (token claim **and** repository), Pinecone namespace per workspace, repository scoped by `workspace_id` (the Cosmos partition key) | `tests/integration/test_isolation.py`, a cross-tenant test per layer; the repository ones now run on SQLite, the Cosmos fake and the Cosmos emulator. `test_cosmos_repo.py` asserts that no request-path call fans out across partitions |
| Audit trail | One append-only row per API call (hashes and counts, never raw text); SQLite triggers reject UPDATE/DELETE; the repository has no mutation method; Cosmos gets a custom append-only role on day 19 | `test_audit.py` (every route must take `audit_event` first), contract test `test_repository_exposes_no_audit_mutation` |
| Secrets | JWT secret must be ≥ 32 bytes in prod; passwords only via `getpass` or stdin, never arguments; gitleaks in pre-commit | `test_auth.py`, `test_create_user.py` |

Open security items: `/review?unmask=true` (with its own audit action) is not built, and the
Cosmos append-only role is a day-19 deploy step.

## Demo

Planned: a fresh clone → `docker compose up -d --build` → `.\scripts\smoke.ps1`, which creates a
user, logs in, asks a question, uploads the synthetic TDS certificate, waits for it to be indexed
and reviews it, in under 10 minutes.

> **Pending:** the demo video and the timed run. The smoke script was run against a local API (steps
> ready → user → token pass, and it stops with exit 1 at `/ask` with no LLM key, as designed). The
> compose stack could not be started on the dev machine: Docker Hub's blob CDN and
> mcr.microsoft.com both reset the connection, so neither the Python base image nor the Azurite /
> Cosmos emulator images could be pulled. CI covers both instead (PR #22): the `cosmos` job ran
> the 30 repository contract and isolation tests on the vNext emulator (30 passed, none skipped),
> and the `docker-image` job built the image, migrated, answered `/health` and loaded both
> embedding models with networking switched off.

## Metrics

| What | Value |
|------|-------|
| Unit tests | 879 (392 at the end of Sprint 2) |
| All tests collected | 995 (44 deselected by default: `integration`, `cosmos`, `eval`) |
| Repository contract tests | 18 × 3 backends (SQLite, Cosmos fake, Cosmos emulator) |
| Docker image | 3.95 GB (the plan expected 2–3 GB; see below) |
| Eval numbers | still pending: no keys (see Sprint 2) |

## What surprised us

- **The emulator decided the Cosmos design.** § 1.6 planned `users` partitioned by `/email` with a
  unique key. The Linux emulator's feature list has no unique key policies and no parallel
  cross-partition queries, and every authenticated request looks a user up by id, which that
  layout can't do as a point read. Users are now partitioned by id, with a `user_emails` claim
  item per email: two point reads at login, one per request, and uniqueness from item ids.
- **Text timestamps sort wrongly unless they're fixed width.** Pydantic drops a zero microsecond
  part, so `…:05Z` sorts after `…:05.5Z`. Both backends now share one fixed-width formatter.
- **Windows PowerShell 5.1 adds a byte order mark to piped text.** The first smoke run created a
  user whose password started with a BOM. `create_user --password-stdin` now drops it, and the
  script sets a BOM-less output encoding.
- **The image is 3.95 GB**, above the 2–3 GB the plan expected. The baked models are well under
  1 GB, so most of it is the dependency tree (Presidio/spaCy, LlamaIndex, ONNX Runtime, the Azure
  and LangChain SDKs). Day 24's cold-start work should measure the layers (`docker history`)
  before trimming.
- **Registries can be down for a whole sprint.** mcr.microsoft.com has been unreachable here since
  day 17; today Docker Hub's CDN was too. Moving the checks into CI was the only way to test the
  image and the emulator.

## Keep / change / try

- **Keep:** one contract suite for every backend, plus an in-memory fake of the cloud service so
  the suite runs on every commit, not only where the emulator runs.
- **Keep:** leak tests that scan what is actually stored and exported (spans, chunks), with a
  negative test proving the scan would catch a leak.
- **Change:** keys and accounts, again. Three sprints of live checks are queued behind them, and
  Sprint 4 (Azure) cannot start without an Azure account and a budget alert.
- **Try:** a CI-first check for anything that pulls images, so a blocked registry on one machine
  doesn't block a day.

## Velocity

- 6 sprint days, 36 commits (excluding merges), 487 more unit tests.
- Every planned feature commit landed except day 13's commit 2 (port the SIH Redact rules: the
  project's source isn't available). Live steps not done: day 14's Phoenix trace, day 15's Swagger
  demo, day 16's Pinecone isolation run, day 17's manual review and visibility-timeout measurement,
  day 18's compose run, image size and demo video.

## Carry-over into Sprint 4

One issue for the live runs (carried from Sprint 2, now including the Sprint 3 checks above), and
one issue per Sprint 4 day:

| Day | Issue |
|----:|-------|
| 19 | #23 Azure foundations: storage + queues, Event Grid, Cosmos DB free tier (6 containers), Key Vault, managed identity + roles |
| 20 | #24 Container Apps: API + indexer job |
| 21 | #25 CI: build, OIDC, deploy, smoke test |
| 22 | #26 CI eval gate + nightly eval |
| 23 | #27 Prove the gate + hardening |
| 24 | #28 Fixes from production, Sprint 4 demo |
| — | #29 Live runs with API keys (everything above marked pending, Sprints 2–3) |

The calculator stretch issues (#10 surcharge, #11 special-rate income) stay open.
