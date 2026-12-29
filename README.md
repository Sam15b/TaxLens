# TaxLens

[![CI](https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Ask a question about Indian tax law and get an answer you can check: every paragraph cites the
section, circular or notification it came from, and personal data is masked before any AI model sees
it.**

```text
POST /ask  {"question": "What is the TDS rate on fees for professional services?"}

{ "answer": "Tax is deducted at 10% on fees for professional services [S1].",
  "found": true,
  "citations": [{ "ref": "S1", "title": "Income-tax Act, 1961, s. 194J", "page": ..., "source_url": ... }],
  "disclaimer": "Informational only. Not legal or tax advice." }
```

(The shape of a response, shortened; not a recorded run.)

> **Status: v1.0.0, feature complete and not deployed.** Everything below is built and tested. The
> live deployment, the LLM scores and a demo video wait for the API keys and an Azure subscription
> ([#29](https://github.com/Sam15b/TaxLens/issues/29)). Every number here comes from a recorded run;
> what hasn't been measured says so. [Limitations](docs/limitations.md) ·
> [Changelog](CHANGELOG.md)

## Why it's interesting

- **Citations are enforced, not requested.** Each `[S1]` is checked against the retrieved sources. If
  the check fails twice, the answer is "not found", never an unsupported claim.
- **Every PR is scored.** 41 golden questions run on a PR, and a drop below a floor or against the
  baseline is flagged in a comment. One setting makes it block the image and the deploy
  ([does it catch a regression?](#quality-gate)).
- **Privacy first.** PAN, Aadhaar, GSTIN, phone numbers, bank details and names are masked before the
  LLM, the search index and the traces. A CI test fails if any of it reaches a trace.
- **One contract, three vector databases.** Pinecone, Qdrant and Oracle implement the same interface
  and the same contract tests ([benchmark](#vector-backends)).
- **Multi-tenant.** Each client has its own Pinecone namespace, checked membership on every request,
  and an append-only audit log.
- **The LLM never does arithmetic.** It extracts the inputs; tested Python computes the tax.
- **Usable by AI agents** through an [MCP server](#use-it-from-an-ai-agent-mcp) that has no more
  rights than any other API user.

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

A question is masked and checked for prompt injection, routed, answered from retrieved sources only,
and its citations are validated before anything is returned. Uploads are queued and indexed by a
separate job, so a 1,000-page Act never blocks the API.
[Components, data model and decisions](docs/01-architecture.md).

| Concern | Choice (all free tiers) |
|---------|--------|
| API | FastAPI, OAuth2 + JWT with scopes |
| Orchestration | LangGraph: Q&A / document review / tax calculator |
| Ingestion | LlamaIndex, PyMuPDF, section-aware chunking |
| LLMs | Gemini, falling back to Groq; Ollama for fully local use |
| Embeddings | On the CPU with FastEmbed: `bge-small-en-v1.5` (dense) + SPLADE (sparse) |
| Vector DB | Pinecone serverless; Qdrant or Oracle Database Free instead |
| App data | SQLite locally, Azure Cosmos DB in the cloud, one `Repository` interface |
| Azure | Container Apps (API + queue-triggered job), Blob, Storage Queue, Event Grid, Key Vault |
| Evals / tracing | Golden set + LangSmith, Arize Phoenix |
| CI/CD | GitHub Actions: lint → test → eval gate → image → deploy → smoke test |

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

Full setup, including downloading and indexing the corpus: [docs/03-local-setup.md](docs/03-local-setup.md).

## Use it from an AI agent (MCP)

Four tools for any MCP client: `ask_tax_question`, `compute_income_tax`, `redact_pii` and
`review_document`. The server only calls the REST API with a service token, so an agent gets the same
scopes, workspace checks, masking and audit log as anyone else.

```powershell
uv run python -m scripts.create_user --email mcp@example.com --service --workspace "Client A"
uv run python -m scripts.issue_token --email mcp@example.com --scope ask --scope redact --scope review
```

It runs as a subprocess of the client (stdio) or as an HTTP service behind its own bearer token:
[setup](docs/09-extensions.md#93-mcp-server), [example with a Hermes agent](docs/examples/hermes-taxlens.md).

## Results

### Quality gate

A metric misses when it is under its floor **or** has dropped too far from the recorded baseline. By
default a miss is a warning, because free LLM tiers run out of daily requests mid-run. With
`enforce = true` in `eval/thresholds.toml` it fails `eval`, which stops the image build and the deploy.

| metric | floor | max drop | measured |
|---|---:|---:|---:|
| hit@5 (a right source in the top 5) | 0.85 | 0.03 | 0.909 (offline, CI subset) |
| citation precision | 0.85 | 0.03 | pending |
| citation validity | 0.98 | 0.03 | pending |
| must-include rate | 0.75 | 0.03 | pending |
| answer correctness (LLM judge) | 0.70 | 0.05 | pending |
| refusal accuracy | 0.85 | 0.03 | pending |
| calculator exact match | 1.00 | 0.03 | pending |

**Does it catch a regression?** Retrieving one chunk instead of eight (`RETRIEVAL_K=1`) is a
one-character change that breaks no unit test. Scored by the same gate script, offline (2026-12-12,
the CI corpus of 1,600 chunks on an in-memory index that ranks like the Pinecone one):

| run | hit@5 | gate |
|---|---:|:---:|
| `k = 8` (default) | 0.909 | ✅ passed |
| `k = 1` | 0.576 | ❌ `0.576 < floor 0.85; dropped 0.333 vs baseline 0.909 (max 0.03)` |

The pending rows need a real LLM. Until the keys exist, CI skips the `eval` job with a notice, and with
it the deploy ([how it is measured](docs/06-evaluation.md),
[live proof, step by step](docs/runbook.md#54-proving-the-gate-once-when-the-keys-exist)).

### Reranking (E8)

Is it worth letting a cross-encoder reorder the top 20 before the best 8 go to the LLM? Same offline
setup, 33 scored questions:

| variant | hit@5 | MRR | added per question, 1 CPU |
|---|---:|---:|---:|
| none (default) | 0.909 | 0.72 | – |
| MiniLM, 80 MB | 0.970 | 0.79 | 2.8 s |
| bge-reranker-v2-m3 int8, 570 MB | 0.939 | 0.86 | 20.8 s |

Better order, but one or two questions for seconds of waiting, so it is off by default
([write-up](docs/experiments/E8-rerank.md)).

### Vector backends

The same 1,600 chunks, vectors and questions on real servers in CI
([setup and caveats](docs/experiments/backends.md)):

<!-- rendered by: uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json -->
| Backend | hit@5 | MRR | citation precision | answer correctness | p50 search ms | p95 search ms | index time (1,600 chunks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qdrant | 0.879 | 0.727 | – | – | 3.2 | 3.8 | 0.7 s |
| oracle | 0.849 | 0.707 | – | – | 4.4 | 10.1 | 1.5 s |
<!-- end rendered -->

Qdrant and Oracle tie on retrieval here (29 and 28 of 33 questions with a right source in the top 5).
The Pinecone row and the answer columns wait for the keys.

### Experiments still to run

The runners exist and the decision rules are written down in advance; the defaults (`alpha` 0.5, chunks
of 512 tokens, `k` 8, Gemini → Groq) only change on a result.

| id | question | run it |
|----|----------|--------|
| [E1](docs/experiments/E1-alpha.md) | How much dense against sparse? Is the section boost worth it? | `python -m eval.experiments E1 E1b` |
| [E2–E4](docs/experiments/E2-E4.md) | Chunk size, contextual header, chunks sent to the LLM | `python -m eval.experiments E2 E3 E4` |
| [E6](docs/experiments/E6-llms.md) | Gemini, Groq's gpt-oss or a local Llama? | `python -m eval.compare_llms` |

## Deployment

`infra/deploy.sh` creates the whole Azure setup and is safe to re-run ([runbook](docs/runbook.md)). It
scales to zero, so idle cost should be about ₹0, and the first request after a quiet spell will wait
for a cold start. The apps hold no keys: a managed identity reads Key Vault, and GitHub deploys over
OIDC. Images are tagged by commit, so a rollback is one command. **It has been tested against a fake
`az` only**; there is no live URL yet.

## Data handling

- The public corpus is Government of India publications, cited with source URLs.
- Client documents are masked before they are chunked, embedded or sent to an LLM. The original file
  stays in Blob Storage until the document is deleted.
- Free tiers of LLM providers may retain prompts. Use paid tiers or the local Ollama model for
  real client data. On the Pinecone Starter plan, data is hosted in the US.
- Outputs are informational and **not tax or legal advice**.

## Limitations

The corpus is 17 documents, the calculator covers FY 2025-26 without surcharge or capital gains, scanned
PDFs are not read, and a valid citation doesn't prove that the sentence is right. The full list, with
where the system is likely to fail: [docs/limitations.md](docs/limitations.md).

## Documentation

| | |
|---|---|
| [Architecture](docs/01-architecture.md) | System design, hybrid search, data model, decisions |
| [Project structure](docs/02-project-structure.md) | Where everything lives |
| [API reference](docs/05-api-reference.md) | `/ask`, `/calculate`, `/review`, `/redact`, `/ingest` |
| [Evaluation](docs/06-evaluation.md) | Golden set, metrics, CI eval gate |
| [Security & compliance](docs/07-security-compliance.md) | PII masking, isolation, audit, prompt injection |
| [Deployment & CI/CD](docs/08-deployment-cicd.md) | Azure (free tiers) + GitHub Actions |
| [Extensions](docs/09-extensions.md) | Qdrant, Oracle, MCP |
| [Build log](docs/04-build-guide.md) and [retros](docs/retros/project.md) | How it was built, day by day |
