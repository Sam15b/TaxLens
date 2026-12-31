<h1 align="center">
  <a href="#try-it">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/hero-still.webp">
      <img src="docs/assets/hero.webp" width="100%" alt="TaxLens: answers on Indian tax law, tied to the page they came from. In the animation, a question has its PAN masked, a magnifying glass finds the words 'five crore rupees' in Notification 10/2023, and red tape ties the answer's citation to them.">
    </picture>
  </a>
</h1>

<p align="center">
  <b>Ask about Indian income tax or GST. TaxLens masks your personal data, finds the law, and shows you
  the exact page behind the answer.</b>
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#run-it-yourself">Run it yourself</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#use-it-from-an-ai-agent-mcp">Use it from an AI agent</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sam15b/TaxLens/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue.svg">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green.svg"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

## Try it

Pick a question to open what TaxLens really replied (recorded on 31 December 2026 with Gemini 3.5
Flash-Lite, on free plans).

<details open>
<summary><b>"My PAN is ABCPE1234F and my company's GST turnover is Rs 7 crore. Do we have to generate e-invoices now?"</b></summary>

> Under Notification No. 13/2020–Central Tax issued under rule 48(4) of the Central Goods and Services
> Tax Rules, 2017, as amended by Notification No. 10/2023–Central Tax with effect from 1 August 2023,
> registered persons whose aggregate turnover in a financial year exceeds Rs 5 crore are required to
> prepare e-invoices in respect of supplies of goods or services or both to a registered person
> **[S2][S3]**. Since your company's GST turnover is Rs 7 crore, which exceeds the Rs 5 crore threshold,
> you are required to generate e-invoices **[S3]**.

| Source | Open the page it cites |
|---|---|
| S2 | [Notification No. 13/2020-Central Tax, page 1](https://gstcouncil.gov.in/sites/default/files/2024-05/notfctn-13-central-tax-english-2020.pdf) |
| S3 | [Notification No. 10/2023-Central Tax, page 1](https://gstcouncil.gov.in/sites/default/files/2024-05/10ct_eng.pdf) |

</details>

<details>
<summary><b>"I am salaried and earn 14 lakh a year. How much income tax under the new regime for 2025-26?"</b></summary>

> Estimated income tax for FY 2025-26 under the new regime: **₹81,900** (including 4% cess).

| Step | Amount |
|---|---:|
| Gross income | ₹14,00,000 |
| Standard deduction | ₹75,000 |
| Taxable income | ₹13,25,000 |
| ₹4,00,000 to ₹8,00,000 at 5% | ₹20,000 |
| ₹8,00,000 to ₹12,00,000 at 10% | ₹40,000 |
| ₹12,00,000 to ₹13,25,000 at 15% | ₹18,750 |
| Health and education cess | ₹3,150 |
| **Total** | **₹81,900** |

The LLM only reads the numbers out of the question. Tested Python code does the arithmetic.

</details>

<details>
<summary><b>"Write me a poem about the sea"</b></summary>

> I can only help with Indian tax law: the Income-tax Acts, CBDT circulars, GST law and notifications,
> and income-tax computations. Please ask a question about those.

</details>

<details>
<summary><b>Mask personal data: "My PAN is ABCPE1234F and my phone is 9876543210"</b></summary>

> My PAN is `<IN_PAN_1>` and my phone is `<PHONE_NUMBER_1>`

This is `POST /redact`. The same masking runs on every question before the LLM sees it.

</details>

Answers are informational only, not legal or tax advice.

## Run it yourself

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and free keys from
[Google AI Studio](https://aistudio.google.com/apikey), [Groq](https://console.groq.com/keys) and
[Pinecone](https://app.pinecone.io).

**1. Get the code and add your keys**

```powershell
git clone https://github.com/Sam15b/TaxLens.git
cd TaxLens
uv sync
Copy-Item .env.example .env     # macOS/Linux: cp .env.example .env
```

In `.env`, fill in `GOOGLE_API_KEY`, `GROQ_API_KEY` and `PINECONE_API_KEY`, and change `JWT_SECRET` to any
random text of 32 characters or more.

**2. Load the law** (once; indexing took about 17 minutes on a Ryzen 5 laptop)

```powershell
uv run alembic upgrade head
uv run python -m scripts.init_pinecone
uv run python -m scripts.download_sources --subset ci --dest data/eval_corpus
uv run python -m scripts.seed_index data/eval_corpus
```

**3. Create your login and start**

```powershell
uv run python -m scripts.create_user --email you@example.com --admin
uv run uvicorn taxlens.main:app
```

**4. Ask.** Open <http://localhost:8000/docs>, click **Authorize**, log in, and send a question to
`POST /ask`.

<details>
<summary><b>Ask from a terminal instead</b></summary>

```bash
TOKEN=$(curl -s localhost:8000/auth/token -d username=you@example.com -d password=YOUR_PASSWORD \
  | python -c "import json,sys; print(json.load(sys.stdin)['access_token'])")

curl -s localhost:8000/ask -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "What e-invoicing threshold applies from 1 August 2023?"}'
```

</details>

<details>
<summary><b>Run the whole stack in Docker</b> (adds PDF upload and review, and traces)</summary>

Do steps 1 and 2 above first, so there is something to search. Then:

```powershell
docker compose up -d --build              # API on :8000/docs, Phoenix traces on :6006
docker compose exec api python -m scripts.create_user --email you@example.com --admin
.\scripts\smoke.ps1                       # or scripts/smoke.sh: user -> /ask -> /ingest -> /review
```

</details>

<details>
<summary><b>Develop and test</b></summary>

```powershell
uv run pytest                             # unit + contract tests, no keys needed
uv run ruff check .; uv run mypy taxlens
docker compose up -d azurite phoenix      # local Blob + Queue and tracing
```

</details>

Everything else, including the full 17-document corpus: [local setup](docs/03-local-setup.md).

## How it works

```mermaid
flowchart LR
  client[Client app / Swagger UI] -->|HTTPS + JWT| api[FastAPI API<br/>Container App]
  hermes[Hermes agent] -->|MCP| mcp[TaxLens MCP server]
  mcp -->|HTTPS + service JWT| api

  api --> guard[Input guard<br/>PII mask + injection check]
  guard --> router[LangGraph router]
  router --> qa[Q&A path]
  router --> review[Review path]
  router --> calc[Tax calculator tool]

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

### What makes it different

- **Citations are enforced, not requested.** Each `[S1]` is checked against the retrieved sources. If
  the check fails twice, the answer is "not found", never an unsupported claim.
- **Privacy first.** PAN, Aadhaar, GSTIN, phone numbers, bank details and names are masked before the
  LLM, the search index and the traces. A CI test fails if any of it reaches a trace.
- **Every PR is scored.** 41 golden questions run on a PR, and a drop below a floor or against the
  baseline is flagged in a comment. One setting makes it block the image and the deploy
  ([does it catch a regression?](#quality-gate)).
- **One contract, three vector databases.** Pinecone, Qdrant and Oracle implement the same interface
  and the same contract tests ([benchmark](#vector-backends)).
- **Multi-tenant.** Each client has its own Pinecone namespace, checked membership on every request,
  and an append-only audit log.

> **Status: v1.0.0, feature complete, runs locally, not deployed.** The Azure deployment is built but
> has not run for real ([#29](https://github.com/Sam15b/TaxLens/issues/29)). Every number here comes
> from a recorded run; what hasn't been measured says so.
> [Limitations](docs/limitations.md) · [Changelog](CHANGELOG.md)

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
| hit@5 (a right source in the top 5) | 0.85 | 0.03 | 0.909 |
| citation precision (cited sources that are right) | 0.85 | 0.03 | 0.929 |
| citation validity (every `[S1]` exists) | 0.98 | 0.03 | 1.000 |
| must-include rate (key facts present) | 0.75 | 0.03 | 0.838 |
| answer correctness (LLM judge) | 0.70 | 0.05 | 0.784 |
| refusal accuracy | 0.85 | 0.03 | 0.878 |
| calculator exact match | 1.00 | 0.03 | 1.000 |

One full local run on 2026-12-30: 41 questions, no errors, 11 documents in Pinecone. Gemini 3.5
Flash-Lite answered and Claude Sonnet 5.6 judged. CI uses a different judge, so its correctness
score can differ ([how it is measured](docs/06-evaluation.md)).

**Does it catch a regression?** Retrieving one chunk instead of eight (`RETRIEVAL_K=1`) is a
one-character change that breaks no unit test. Scored by the same gate script, offline (2026-12-12,
the CI corpus of 1,600 chunks on an in-memory index that ranks like the Pinecone one):

| run | hit@5 | gate |
|---|---:|:---:|
| `k = 8` (default) | 0.909 | ✅ passed |
| `k = 1` | 0.576 | ❌ `0.576 < floor 0.85; dropped 0.333 vs baseline 0.909 (max 0.03)` |

To see the gate stop a real deploy, follow the
[step-by-step proof](docs/runbook.md#54-proving-the-gate-once-when-the-keys-exist).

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
The Pinecone row and the answer columns have not been run yet.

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
