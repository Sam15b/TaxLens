# Changelog

Grouped by sprint. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-27

First release. Feature complete and tested; the live deployment and the LLM evaluation are still to
run ([limitations](docs/limitations.md)).

### Sprint 1: ingestion, retrieval, first cited answers (days 1–6)

**Added**
- A corpus of 17 public sources with checksums, a downloader, and PDF loading with header, hyphen and
  Hindi clean-up.
- Section-aware chunking with a contextual header, page numbers and extracted metadata.
- A `Repository` interface with a SQLite backend, Alembic migrations and an append-only audit table.
- Local BGE + SPLADE embeddings, a `VectorStore` interface and the Pinecone hybrid store with an RRF
  section boost.
- Gemini → Groq → Ollama provider factory, validated `[S#]` citations and `POST /ask`.

**Fixed**
- Gazette PDFs whose text is stored as glyph codes, and the 1961 Act's section headings.

### Sprint 2: routing, calculator, evaluation (days 7–12)

**Added**
- A LangGraph router (question, calculation, refusal) with one citation retry and a "not found" exit.
- A deterministic FY 2025-26 tax calculator with its rules in YAML.
- A 100-question golden set checked against the source text, deterministic evaluators, an LLM judge
  and an eval runner with LangSmith experiments.
- Phoenix tracing, request ids and an eval gate with floors and regression limits.
- An offline retrieval experiment runner (E1–E4).

### Sprint 3: privacy, security, asynchronous indexing (days 13–18)

**Added**
- Indian PII recognizers, consistent placeholders and `POST /redact`. Questions are masked before the
  LLM and traces, client documents before chunking.
- Prompt-injection scoring of questions and documents.
- Password login with argon2 and JWTs, scopes, workspace isolation, an audit log and document
  deletion.
- `POST /ingest` with a queue worker and a poison queue, and `POST /review`.
- A Docker image, a compose stack, a Cosmos DB repository and a smoke script.

### Sprint 4: Azure and CI/CD (days 19–24)

**Added**
- `infra/deploy.sh` for storage, Event Grid, Cosmos DB, Key Vault, a managed identity and Container
  Apps, and a runbook.
- CI that builds, evaluates, deploys over OIDC and smoke-tests; a nightly eval; secret scanning.
- Rate limits, upload limits, a dependency audit and Dependabot.

**Fixed**
- Provider and search outages answered with a bare 500 (#40).
- The indexer running out of memory and losing long jobs (#41).
- `/review` returning nothing right after indexing (#42).
- Dependabot failing on every Python update (#43).

**Changed**
- The image to pull shrank from 1,245 to 917 MB, and the API loads its models at startup.

### Sprint 5: extensions and release (days 25–30)

**Added**
- Qdrant and Oracle Database Free as vector backends, one contract suite for all three, and a
  benchmark on real servers.
- An LLM comparison runner (E6).
- An MCP server with four tools over stdio or token-protected HTTP, and `POST /calculate`.
- Optional reranking, local or hosted by Pinecone, off by default (E8).

**Fixed**
- Source downloads from servers that don't send their intermediate certificate.

[1.0.0]: https://github.com/Sam15b/TaxLens/releases/tag/v1.0.0
