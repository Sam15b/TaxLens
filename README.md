# TaxLens

[![CI](https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**An AI tax & legal document assistant for Indian tax law.** It answers questions about the
Income-tax Acts (1961 and 2025), CBDT circulars and GST notifications, and every answer cites its
sources. It reviews uploaded client documents, and it masks personal data (PAN, Aadhaar, GSTIN,
names, phone numbers) **before** any text reaches an LLM.

> **Status:** 🚧 Sprints 1–4 done in code ([retro 1](docs/retros/sprint-1.md),
> [retro 3](docs/retros/sprint-3.md)). Finished: ingestion of the
> public corpus (Acts, circulars, GST notifications) into a Pinecone hybrid index (BGE + SPLADE,
> RRF section boost), a Gemini → Groq LLM factory, and `POST /ask`, which answers with validated
> `[S#]` citations or "not found". Sprint 2, days 7–8: the LangGraph router (qa / calc / refuse)
> with guards and a citation retry loop, and a deterministic FY 2025-26 tax calculator (the LLM
> only extracts the inputs). Days 9–10: a 100-question golden set checked against the source text,
> deterministic evaluators plus an LLM judge, and an eval runner. Day 11: Phoenix tracing
> (one trace per request, `trace_id` + `X-Request-Id` in responses), LangSmith datasets and
> experiments, and an eval gate that fails on floors or regressions. Day 12: a retrieval
> experiment runner (E1–E4) on an offline hybrid index; the runs themselves and the first eval
> baseline are still to do ([eval results](#eval-results)). Sprint 2 is done
> ([retro](docs/retros/sprint-2.md)). Sprint 3, day 13: PII masking for Indian documents (PAN,
> Aadhaar, GSTIN, IFSC, bank account, phone, email, names) and `POST /redact`. Day 14:
> every question is masked before the LLM or a trace sees it (a CI test fails if PII reaches a
> span), prompt injections are refused, and suspicious chunks are kept out of retrieval. Day 15:
> OAuth2 password login with JWTs, scopes on every route (`ask`, `redact`, ...) and workspace
> membership checked against the database on each request. Day 16: client workspaces are isolated
> in Pinecone and the repository (a cross-tenant test per layer), every API call writes one
> append-only audit row that admins can list, and documents can be deleted everywhere. Day 17:
> `POST /ingest` stores uploads in Blob and queues them; a worker (`--loop` locally, `--once` as a
> job, poison queue after 5 failures) masks client text before chunking and indexes it; and
> `POST /review` returns masked findings that cite the public corpus. Day 18: `docker compose up`
> runs the whole stack (models baked into the image, migrations on start, health checks), the
> Cosmos DB repository passes the same contract tests as SQLite (on the emulator in CI), and a
> smoke script runs the demo end to end. Sprint 4, day 19: `infra/deploy.sh` provisions the
> Azure foundations (storage + queues, Event Grid, free-tier Cosmos DB, Key Vault, a managed
> identity with data-plane roles) and is safe to re-run; it's tested against a fake `az`, and the
> first real run is still to do. Day 20: the same script deploys the API as a scale-to-zero
> Container App and the indexer as a queue-triggered Container Apps Job, both running a public
> GHCR image with a managed identity and Key Vault references (no keys in the apps); a
> [runbook](docs/runbook.md) covers the first deployment, logs, rollback and clean-up. Day 21: CI
> builds every PR, and every merge to `main` pushes a `sha-<commit>` image, deploys it over OIDC
> (no Azure secrets in GitHub) and smoke-tests the new revision; `/ready` checks every dependency
> and gitleaks scans each change. Day 22: every PR runs the 41-question CI subset against its own
> throwaway Pinecone namespaces and gets one comment with the metrics table, edited on each push;
> a failed gate stops the image build and so the deploy. A nightly run scores the whole golden set
> as a LangSmith experiment, and the baseline only changes through a PR a workflow opens. The
> first live runs wait for the API keys. Day 23: the gate fails a deliberately worse retrieval
> setting in an offline run ([quality gate](#quality-gate)); rate limits on `/ask`, `/review` and
> login; uploads are cut off at the size limit before authentication, and password-protected or
> overlong PDFs fail with a clear reason; `pip-audit` and Dependabot watch the dependencies. Day 24:
> four bugs found by using the app with failing providers and real memory limits are fixed (503s
> instead of bare 500s, an indexer that fits its 2 GiB and survives documents that take hours, no
> review of a half-visible document, working Dependabot updates), and the image is a quarter
> smaller. Sprint 4 is done in code ([retro](docs/retros/sprint-4.md)); the live deployment and the
> demo wait for the keys. Day 25: `VECTOR_BACKEND=qdrant` swaps in a Qdrant backend (dense + BM25,
> RRF on the server), and one contract suite now tests Pinecone and Qdrant alike: in process on
> every PR, against a real server in CI. Day 26: `VECTOR_BACKEND=oracle` runs on Oracle Database
> Free (AI Vector Search + Oracle Text, RRF in Python) and passes the same contract suite on a real
> database in CI, so three backends now pass one set of tests. Day 27: a benchmark of those
> backends on the same corpus and questions, measured on real Qdrant and Oracle servers in CI
> ([vector backends](#vector-backends)), and an E6 runner comparing Gemini, Groq-Llama and a local
> Llama with identical retrieval and one judge ([answer models](#answer-models-e6)); the Pinecone
> row and the LLM numbers wait for the keys. Day 28: an MCP server gives AI agents four TaxLens
> tools through the REST API ([setup](#use-it-from-an-ai-agent-mcp)), and `POST /calculate` computes
> tax without an LLM. Day 29: the MCP server over HTTP behind its own token, and optional reranking,
> measured and left off ([E8](docs/experiments/E8-rerank.md)); the Hermes agent run waits for the
> keys. Next: day 30, the release
> ([progress](docs/04-build-guide.md#week-5--extensions-and-polish)).

## Why it's interesting

- **Citations are enforced, not just requested.** Every `[S1]` reference is checked against the
  retrieved sources. An answer whose citations don't check out is never returned as a sourced answer.
- **An eval gate in CI.** A golden set of about 100 questions runs on every PR, and the PR fails if
  retrieval or answer accuracy drops below a threshold.
- **PII masking first.** Presidio plus custom Indian recognizers mask PII before any LLM call and
  before anything is traced.
- **Hybrid retrieval.** Pinecone combines dense (BGE) and sparse (SPLADE) vectors, with
  a boost for exact section matches such as `80C`, `194J` and `Circular 3/2025`.
- **One contract, several vector stores.** `VECTOR_BACKEND=qdrant` swaps in Qdrant (dense + BM25,
  fused by RRF on the server). The same contract tests run on both backends
  ([how they differ](docs/09-extensions.md#qdrant-backend-built-on-day-25)).
- **Multi-tenant.** Each client workspace gets its own Pinecone namespace, and every repository
  call is scoped to a workspace. There is also an append-only audit log.

## Architecture

```mermaid
flowchart LR
  client[Client app / Swagger UI] -->|HTTPS + JWT| api[FastAPI API<br/>Container App]
  hermes[Hermes agent] -->|MCP| mcp[TaxLens MCP server]
  mcp -->|HTTPS + service JWT| api

  api --> guard[Input guard<br/>PII mask + injection check]
  guard --> graph[LangGraph router]
  graph --> qa[Q&A path]
  graph --> review[Review path]
  graph --> calc[Tax calculator tool]

  qa --> store[(Pinecone<br/>hybrid index<br/>namespace per workspace)]
  review --> store
  qa --> llm[LLM provider factory<br/>Gemini / Groq / Ollama]
  review --> llm
  calc --> llm

  api -->|upload| blob[(Blob Storage)]
  api -->|enqueue job| queue[[Storage Queue<br/>ingest-jobs]]
  blob -. BlobCreated on public/ .-> eg[Event Grid] -.-> queue
  queue --> job[Indexer<br/>Container Apps Job]
  job -->|read file| blob
  job -->|chunks + embeddings| store

  api --> appdb[(Repository<br/>SQLite local / Cosmos DB cloud<br/>users, workspaces,<br/>documents, audit_log)]
  job -->|status| appdb
  api -. OTLP traces .-> phoenix[Arize Phoenix]
  job -. OTLP traces .-> phoenix
  kv[Key Vault] -. secrets via managed identity .-> api
  kv -.-> job
```

A question is masked and checked for injection, routed, answered from retrieved sources only, and
its citations are validated before anything is returned. Uploads are queued and indexed by a
separate job, so a 1,000-page Act never blocks the API.
[More: components, data model, decisions](docs/01-architecture.md).

## Deployment on Azure (free tiers)

> **Status:** scripted and tested, **not live yet**: the first real run waits for the Azure
> subscription and the API keys ([#29](https://github.com/Sam15b/TaxLens/issues/29)).

`infra/deploy.sh` creates everything below and is safe to re-run
([runbook](docs/runbook.md)). Expected cost while idle: about ₹0.

| Resource | Used for | Free tier |
|---|---|---|
| Container App `ca-taxlens-api` | The API, 1 CPU / 2 GiB, 0–1 replicas | Monthly free grant; nothing while idle |
| Container Apps Job `caj-taxlens-indexer` | Indexing, started by queue messages | Same grant; runs only when there is work |
| Cosmos DB for NoSQL | Users, workspaces, documents, audit log | 1,000 RU/s + 25 GB |
| Storage account | Uploaded PDFs, `ingest-jobs` and `ingest-poison` queues | Pennies |
| Event Grid | Bulk-loaded public PDFs → queue | Covers this volume |
| Key Vault + managed identity | Secrets; the apps hold no keys | Pennies; identity free |
| Pinecone Starter, GHCR | Vectors; the public Docker image | Free |

**How CI deploys.** On a PR: lint, tests, the Cosmos emulator, secret scan, the eval gate, and the
image built and run under its replica's limits. On `main` the image is pushed to GHCR as
`sha-<commit>`, deployed over OIDC (no Azure secret in GitHub), and smoke-tested: `/ready`,
`/health`, one `/ask`. If the eval gate fails, or is skipped because its keys aren't set, nothing
is deployed. A rollback is one command, since tags are never reused.

## Stack (free tiers to start)

| Concern | Choice |
|---------|--------|
| API | FastAPI, OAuth2 + JWT, OpenAPI docs |
| Orchestration | LangGraph router: Q&A / document review / tax calculator |
| Ingestion | LlamaIndex, PyMuPDF, section-aware chunking |
| LLMs | Gemini API (primary), Groq (fallback), Ollama (local Llama) |
| Embeddings | FastEmbed, run locally: `bge-small-en-v1.5` (dense) + SPLADE (sparse) |
| Vector DB | Pinecone serverless (Starter plan), one namespace per workspace; Qdrant (dense + BM25) as a second backend |
| App data | SQLite (local/CI) and Azure Cosmos DB (free tier), behind a `Repository` interface |
| Async indexing | Azure Storage Queue → Container Apps Job |
| Hosting / secrets | Azure Container Apps, Key Vault, managed identity |
| Evals / tracing | Golden set + LangSmith experiments, Arize Phoenix |
| CI/CD | GitHub Actions: lint → test → eval gate → Docker build → deploy |

## Quick start

The whole stack (API, indexing worker, Azurite for Blob + Queue, Phoenix for traces) in Docker:

```powershell
# prerequisites: Docker Desktop
git clone https://github.com/Sam15b/TaxLens.git; cd TaxLens
Copy-Item .env.example .env               # fill in the free-tier keys: GOOGLE_API_KEY / GROQ_API_KEY,
                                          # PINECONE_API_KEY (it starts without them, but can't answer)
docker compose up -d --build              # API on http://localhost:8000/docs, Phoenix on :6006
docker compose exec api python -m scripts.create_user --email you@example.com --admin
.\scripts\smoke.ps1                      # or scripts/smoke.sh: user -> /ask -> /ingest -> /review
```

For development, with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```powershell
uv sync                                   # .venv with exact versions from uv.lock
# or: py -3.12 -m venv .venv; .venv\Scripts\activate; python -m pip install -r requirements-dev.txt
uv run pytest                             # unit + contract tests (SQLite and a Cosmos fake)
docker compose up -d azurite phoenix      # just the emulators, then:
uv run alembic upgrade head; uv run uvicorn taxlens.main:app --reload
```

Full setup: [docs/03-local-setup.md](docs/03-local-setup.md).

## Use it from an AI agent (MCP)

An MCP server gives any MCP client four tools: `ask_tax_question`, `compute_income_tax`,
`redact_pii` and `review_document`. It only calls the REST API with a service token, so the agent
gets the same scopes, workspace checks, masking and audit log as any other user.

```powershell
uv run python -m scripts.create_user --email mcp@example.com --service --workspace "Client A"
uv run python -m scripts.issue_token --email mcp@example.com --scope ask --scope redact --scope review
```

Then add the server to your client's config, over stdio or token-protected HTTP:
[MCP setup](docs/09-extensions.md#93-mcp-server), [Hermes example](docs/examples/hermes-taxlens.md).

## Project layout

```text
taxlens/        application package (api, agent, ingestion, retrieval, llm, tools, security, storage, worker, ...)
tests/          unit / integration / eval tests
eval/           golden set, evaluators, thresholds for the CI gate
data/           source manifest (PDFs are downloaded, not committed)
scripts/        download, seed, init Pinecone, create user
infra/          Azure provisioning
docs/           architecture and build guide
```

Details: [docs/02-project-structure.md](docs/02-project-structure.md).

## Documentation

| | |
|---|---|
| [Architecture](docs/01-architecture.md) | System design, Pinecone hybrid search, data model, decisions |
| [Build guide](docs/04-build-guide.md) | 5-week plan with code skeletons |
| [API reference](docs/05-api-reference.md) | `/ask`, `/calculate`, `/review`, `/redact`, `/ingest` contracts |
| [Evaluation](docs/06-evaluation.md) | Golden set, metrics, CI eval gate |
| [Security & compliance](docs/07-security-compliance.md) | PII masking, isolation, audit, prompt injection |
| [Deployment & CI/CD](docs/08-deployment-cicd.md) | Azure (free tiers) + GitHub Actions |

## Quality gate

Every PR runs 41 golden questions through the whole system, and a PR that makes the answers worse
can't reach production: a red `eval` job stops the image build, and so the deploy. A metric fails
when it is under its floor **or** has dropped too far from the recorded baseline.

| metric | floor | max drop vs baseline |
|---|---:|---:|
| hit@5 (a right source in the top 5) | 0.85 | 0.03 |
| citation precision | 0.85 | 0.03 |
| citation validity | 0.98 | 0.03 |
| must-include rate | 0.75 | 0.03 |
| answer correctness (LLM judge) | 0.70 | 0.05 |
| refusal accuracy | 0.85 | 0.03 |
| calculator exact match | 1.00 | 0.03 |

**Does it catch a regression?** Retrieving one chunk instead of eight (`RETRIEVAL_K=1`) is a
one-character change that breaks no unit test. Scored by the same gate script:

| run | hit@5 | gate |
|---|---:|:---:|
| `k = 8` (current default) | 0.909 | ✅ passed |
| `k = 1` | 0.576 | ❌ `0.576 < floor 0.85; dropped 0.333 vs baseline 0.909 (max 0.03)` |

These are **offline, retrieval-only** runs (2026-12-12): the CI corpus (1,600 chunks) and subset on
the in-memory index that ranks like the Pinecone one, so the LLM metrics aren't scored. The live
demo, a PR with a red `eval` check, needs the API keys in the repository and is still to do
([steps](docs/runbook.md#54-proving-the-gate-once-when-the-keys-exist)); its link and
screenshot go here. Until the keys are set, the `eval` job is skipped with a notice.

## Eval results

> **No live numbers yet.** The eval pipeline is complete, but the full run (and with it
> `eval/baseline.json`) needs the Pinecone, Gemini/Groq and LangSmith keys. The offline retrieval
> experiments need no keys; so far only the gate check above has run, on the CI subset. Every
> cell below is filled from a recorded run, never estimated.

**How it's measured** ([details](docs/06-evaluation.md)): a 100-question golden set, each
answer checked against the source text (Act sections, old→new Act mappings, CBDT circulars, GST
notifications, calculations, multi-hop and out-of-scope questions). Deterministic evaluators score
retrieval and citations, and an LLM judge from a different provider scores answer correctness.
CI fails a PR that drops below a floor or regresses against the baseline.

| metric | floor | current |
|---|---:|---:|
| hit@5 | 0.85 | pending |
| citation precision | 0.85 | pending |
| citation validity | 0.98 | pending |
| must-include rate | 0.75 | pending |
| answer correctness (judge) | 0.70 | pending |
| refusal accuracy | 0.85 | pending |
| calculator exact match | 1.00 | pending |

### Retrieval experiments

Each experiment changes one setting. `uv run python -m eval.experiments E1 E1b` runs them
offline on a local index that scores exactly like the Pinecone one (BGE + SPLADE, `alpha`-weighted,
RRF section boost); `--backend pinecone --full --langsmith` reruns them live as LangSmith
experiments.

| id | question | values | result | write-up |
|----|----------|--------|--------|----------|
| E1 | dense vs sparse weight (`HYBRID_ALPHA`) | 1.0 / 0.7 / 0.5 / 0.3 / 0.0 | pending | [E1](docs/experiments/E1-alpha.md) |
| E1b | section-boost query on/off | on / off × each alpha | pending | [E1](docs/experiments/E1-alpha.md) |
| E2 | chunk size | 256 / 512 / 1024 | pending | [E2–E4](docs/experiments/E2-E4.md) |
| E3 | contextual chunk header | on / off | pending | [E2–E4](docs/experiments/E2-E4.md) |
| E4 | chunks sent to the LLM (`k`) | 4 / 8 / 12 | pending | [E2–E4](docs/experiments/E2-E4.md) |
| E8 | reranking the top 20 | none / MiniLM / bge-reranker-v2-m3 | hit@5 0.909 / 0.970 / 0.939, MRR 0.72 / 0.79 / 0.86, at 0 / 2.8 / 20.8 s on one CPU: off by default | [E8](docs/experiments/E8-rerank.md) |

Current defaults: `alpha = 0.5`, chunk 512 / overlap 64, header on, section boost on, `k = 8`.
They change only when an experiment says so. A Phoenix trace screenshot comes with the first
live run.

### Vector backends

The same corpus (1,600 chunks with the same BGE vectors), questions and timing loop on each
`VectorStore` backend: `uv run python -m eval.benchmark_backends`, run by CI's `benchmark`
workflow on real Qdrant and Oracle servers.
[Setup, interpretation and caveats](docs/experiments/backends.md).

<!-- rendered by: uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json -->
| Backend | hit@5 | MRR | citation precision | answer correctness | p50 search ms | p95 search ms | index time (1,600 chunks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qdrant | 0.879 | 0.727 | – | – | 3.2 | 3.8 | 0.7 s |
| oracle | 0.849 | 0.707 | – | – | 4.4 | 10.1 | 1.5 s |
<!-- end rendered -->

At this size the two measured backends tie on retrieval (29 vs 28 of 33 questions with a right
source in the top 5; the Pinecone-equivalent local index gets 30), and both answer in a few
milliseconds (median) on the same machine; Oracle's p95 is longer. A second run agreed on the
scores, with every latency about 60% higher on a slower runner. Pinecone (over the network, so not directly
comparable) and the answer columns wait for the API keys (#29).

### Answer models (E6)

Gemini 2.5 Flash, Groq's Llama 3.3 70B and Ollama's Llama 3.1 8B on the CI subset, with the same
retrieved chunks for all three, no fallback, and one judge from a third family:
`uv run python -m eval.compare_llms`. [Method and decision rules](docs/experiments/E6-llms.md).

| Model | answer correctness | citation validity | p50 s | p95 s | tokens / question |
|---|---:|---:|---:|---:|---:|
| gemini:gemini-2.5-flash | pending | | | | |
| groq:llama-3.3-70b-versatile | pending | | | | |
| ollama:llama3.1:8b | pending | | | | |

Pending the Gemini and Groq keys and a running Ollama (#29). The rule is fixed in advance: the
default is the most correct model that clears the 0.98 citation-validity floor, the fallback the
best model from another provider, and Ollama the choice when a document must stay on the machine.
Until the run, the defaults stay Gemini → Groq.

## Data handling

- The public corpus is Government of India publications, cited with source URLs.
- Client documents are masked before they are chunked, embedded or sent to an LLM.
- Free tiers of LLM providers may retain prompts. Use paid tiers or the local Ollama model for
  real client data. On the Pinecone Starter plan, data is hosted in the US.
- Outputs are informational and **not tax or legal advice**.
