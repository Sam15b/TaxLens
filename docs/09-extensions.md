# 9. Extensions (week 5)

## 9.1 One `VectorStore` interface, three backends

| Backend | Hybrid strategy | Why it's worth having | Run locally |
|---------|-----------------|-----------------------|-------------|
| **Pinecone** (primary) | Dense + SPLADE sparse in one dotproduct index, `alpha` weighting, section boost with RRF | Managed, namespaces per tenant | Cloud only (Starter plan); tests use their own namespace |
| **Qdrant** | Dense + sparse BM25 vectors, server-side RRF via the Query API | Purpose-built vector DB, free cloud tier, shows a second design | `docker compose --profile qdrant up -d` |
| **Oracle Database Free (AI Vector Search)** | `VECTOR_DISTANCE` + Oracle Text `CONTAINS`, RRF in Python | Relevant for Oracle interviews; enterprise DB with native vectors | `docker compose --profile oracle up -d` |

The factory picks one from config:

```python
# taxlens/retrieval/factory.py
from functools import lru_cache
from taxlens.config import settings
from taxlens.retrieval.base import VectorStore

@lru_cache
def get_vector_store() -> VectorStore:
    match settings.vector_backend:
        case "pinecone":
            from taxlens.retrieval.pinecone_store import PineconeStore
            return PineconeStore(settings.pinecone_index, alpha=settings.hybrid_alpha)
        case "qdrant":                            # needs: uv sync --extra extensions
            from taxlens.retrieval.qdrant_store import QdrantStore
            return QdrantStore.from_settings()    # creates the collection on first use
        case "oracle":                            # needs: uv sync --extra extensions
            from taxlens.retrieval.oracle_store import OracleStore
            return OracleStore.from_settings()    # a pool; creates the table on first use
    raise ValueError(settings.vector_backend)
```

### Contract tests: the same tests for every backend

```python
# tests/integration/test_vector_store_contract.py
import pytest
from taxlens.retrieval.base import SearchFilters

# The real list is VECTOR_BACKENDS in tests/conftest.py: "qdrant-local" (in-process, every run),
# "qdrant" (-m qdrant, a server), "oracle" (-m oracle, Oracle Database Free) and "pinecone"
# (-m integration, needs the key).
BACKENDS = ["pinecone", "qdrant", "oracle"]

@pytest.fixture(params=BACKENDS)
def store(request, backend_factory):          # backend_factory skips if the service isn't up
    return backend_factory(request.param)

def test_workspace_isolation(store, make_chunk):
    store.upsert([make_chunk(workspace="A", text="Section 80C deduction limit")])
    hits = store.hybrid_search(query_text="80C", query_vector=vec("80C"), workspace_ids=["B"])
    assert hits == []

def test_keyword_beats_vector_on_section_ids(store, make_chunk):
    store.upsert([make_chunk(workspace="P", text="194J fees for professional services", section="194J"),
                  make_chunk(workspace="P", text="payments to contractors", section="194C")])
    hits = store.hybrid_search(query_text="194J", query_vector=vec("194J"), workspace_ids=["P"], k=1)
    assert hits[0].metadata["section"] == "194J"

def test_suspicious_chunks_excluded_by_default(store, make_chunk): ...
def test_delete_document_removes_all_chunks(store, make_chunk): ...
def test_upsert_is_idempotent(store, make_chunk): ...
def test_filters_doc_type_and_issued_after(store, make_chunk): ...
```

This gives you a concrete interview story: "I defined the contract once, and three very different
databases pass the same tests."

### Qdrant backend (built on day 25)

`taxlens/retrieval/qdrant_store.py`. It passes the contract suite in Qdrant's in-process mode on
every CI run and against a real server in CI's `qdrant` job.

**Run it locally**

```powershell
uv sync --extra extensions                       # qdrant-client (not in the Docker image)
docker compose --profile qdrant up -d qdrant     # qdrant/qdrant:v1.20.4 on :6333
$env:VECTOR_BACKEND = "qdrant"                   # or VECTOR_BACKEND=qdrant in .env
uv run python -m scripts.seed_index data/raw --only cbdt-circular-2025-03
uv run pytest -m qdrant                          # the contract suite on that server
```

The collection (`QDRANT_COLLECTION`, default `taxlens-chunks`) and its payload indexes are created
on first use. `QDRANT_URL=:memory:` runs Qdrant inside the process, with no server and nothing kept.
That's enough for tests and a quick look, but not for the API and the worker, which are separate
processes. `QDRANT_API_KEY` is only needed for Qdrant Cloud (its free tier is a 1 GB cluster).
Switch back with `VECTOR_BACKEND=pinecone`. Each backend keeps its own index, so the corpus has to be
seeded into each one you use.

**How it's built**

- One collection holds every workspace. Every read filters on `workspace_id` (a `MatchAny` on the
  workspaces the caller may see), which has a keyword payload index with `is_tenant=true`.
  `document_id` and `section` have keyword indexes too.
- Named vectors: `dense` (the shared BGE vector, 384 dimensions, cosine) and `bm25`, a sparse vector
  with the `IDF` modifier. FastEmbed's `Qdrant/bm25` (`QDRANT_SPARSE_MODEL`) gives the BM25
  term-frequency part locally, and the server adds the IDF from the collection's own statistics.
- Point id = `uuid5(NAMESPACE_URL, "<workspace_id>/<chunk_id>")`, and `chunk_id` stays in the
  payload. The workspace is part of the id because chunk ids are unique only within a workspace.
  Without it, one tenant's upsert could overwrite another tenant's chunk with the same id. The
  contract suite has a test for that case.
- `hybrid_search` is one `query_points` call. The dense and BM25 prefetches are fused on the server
  with `RrfQuery(rrf=Rrf(k=60))`, the constant `fusion.rrf_fuse` uses. When the question names a
  section, that fused list becomes one prefetch and the same search restricted to the named
  sections becomes a second, and the two are fused again. This mirrors the Pinecone store (RRF of
  the hybrid list and the boost list). As a flat third prefetch, the boost would get a third of the
  vote instead of half, and the named section would no longer reach the top.
- Upserts use `wait=True`, so a chunk is searchable as soon as `upsert` returns, and
  `document_count` is exact. Deletes use a filter: `document_id` + `workspace_id` for a document,
  `workspace_id` alone for a workspace.
- With `VECTOR_BACKEND=qdrant`, the warm-up and `/ready` load BM25 instead of SPLADE.

**Pinecone vs Qdrant**

| | Pinecone (primary) | Qdrant |
|---|---|---|
| Hosting | Managed serverless (Starter plan, us-east-1) | Self-hosted container, or Qdrant Cloud |
| Keyword side | SPLADE, a learned sparse model (~1 GB of RAM at batch 1) | BM25, a tokenizer and stemmer (a few MB), IDF on the server |
| Fusion | `alpha·dense + (1 − alpha)·sparse` in one dotproduct query; RRF only for the section boost | RRF on ranks, in the server (no `alpha` to tune) |
| Tenancy | A namespace per workspace | One collection, a tenant payload index and a filter on every query |
| Consistency | Eventual: writes become visible after a few seconds | `wait=True`: visible when the call returns |
| Cost | Free up to the Starter limits | Free locally; you run and back up the server yourself |

RRF ignores score magnitudes, so a very confident dense match counts no more than a weak one at the
same rank. `alpha` keeps that information, but it has to be tuned (docs/experiments/). BM25 matches
only words that appear in the text, while SPLADE also adds related terms. In return, BM25 is cheap
enough that the indexer needs far less memory.

An offline check on the CI corpus (1,600 chunks with the same cached BGE vectors) and the 41-question
CI subset gave these retrieval-only scores at `k=8`: hit@5 **0.879** and MRR 0.742 for Qdrant in
process. On the same data, the Pinecone-equivalent hybrid scores 0.909 and dense only 0.79 (the gate's
floor is 0.85). At `k=1` Qdrant gets 0.606. The full comparison, with answer metrics and latency
per backend, is day 27's benchmark below.

### Oracle backend (built on day 26)

`taxlens/retrieval/oracle_store.py`, with its schema in `taxlens/retrieval/oracle_schema.sql`. It
passes the same contract suite on Oracle Database Free 23.26.4 (Oracle AI Database 26ai) in CI's
`oracle` job.

**Run it locally**

```powershell
uv sync --extra extensions                       # python-oracledb, thin mode: no Oracle client
docker compose --profile oracle up -d oracle     # gvenzl/oracle-free:23.26.4-faststart on :1521
uv run python -m scripts.init_oracle             # creates the table and 3 indexes; safe to re-run
$env:VECTOR_BACKEND = "oracle"                   # or VECTOR_BACKEND=oracle in .env
uv run python -m scripts.seed_index data/raw --only cbdt-circular-2025-03
uv run pytest -m oracle                          # the contract suite + the schema tests
```

`ORACLE_DSN` (default `localhost:1521/FREEPDB1`), `ORACLE_USER`, `ORACLE_PASSWORD` and
`ORACLE_TABLE` (default `chunks`) select the database and table. The defaults match the compose
container's app user; set your own password anywhere else. The store also creates whatever is
missing on first use, so `init_oracle` is only for setting up ahead of time or checking. The image
must not be a `-slim` one: those have Oracle Text uninstalled, and the `CONTEXT` index fails.

To look at the vectors yourself (SQLcl, or SQL Developer on `localhost:1521/FREEPDB1`), with the
first chunk's own vector as the query:

```sql
SELECT chunk_id, ROUND(VECTOR_DISTANCE(embedding, q.v, COSINE), 4) AS distance
FROM chunks, (SELECT embedding AS v FROM chunks FETCH FIRST 1 ROWS ONLY) q
ORDER BY distance
FETCH APPROX FIRST 5 ROWS ONLY;
```

**How it's built**

- One table holds every workspace, with `workspace_id` in every `WHERE` and an index on
  `(workspace_id, document_id)`. The primary key is `uuid5("<workspace_id>/<chunk_id>")`, the
  Qdrant point id: the contract test with the same chunk id in two workspaces needs that.
- `embedding VECTOR(384, FLOAT32)` with an IVF index (`ORGANIZATION NEIGHBOR PARTITIONS`, cosine,
  target accuracy 95). HNSW would be faster, but it lives in the vector memory pool, which a DBA
  has to size (`VECTOR_MEMORY_SIZE`). IVF works with the defaults. `suspicious` is a SQL `BOOLEAN` (new in 23ai).
- An Oracle Text `CONTEXT` index on `content` with `SYNC (ON COMMIT)`: rows are searchable by
  `CONTAINS` once the upsert commits, so `document_count` is exact and the contract suite needs
  no waiting.
- Upserts are `MERGE INTO ... USING (SELECT :id AS id, ... FROM dual)` through `executemany` in
  batches of 100, one commit per call. Vectors are bound as `array.array("f", vec)`, which the
  driver sends as `VECTOR`. `setinputsizes` gives the CLOB, VECTOR, DATE, NUMBER and BOOLEAN binds
  their types; otherwise a batch whose first row has `None` in a column binds that column as text.
- `hybrid_search` runs two legs that return ids only: `ORDER BY VECTOR_DISTANCE(embedding, :q,
  COSINE) FETCH APPROX FIRST 40 ROWS ONLY`, and `CONTAINS(content, :q, 1) > 0 ORDER BY SCORE(1)
  DESC`. `fusion.rrf_fuse` merges them (`k=60`, the constant the other stores use), and one
  `WHERE id IN (...)` query loads the winners, with CLOBs fetched as `str` in the same round trip.
  A named section adds the same two legs restricted to it, fused into a boost list that gets half
  of the vote, as in Pinecone and Qdrant.
- `to_oracle_text_query` makes the keyword query from free text. Only runs of letters and digits
  become terms, each wrapped in braces (`{194j}`), which Oracle Text reads literally: no operator
  (`NOT`, `NEAR`, `ABOUT`), wildcard or special character survives. Terms are joined with `ACCUM`,
  so a chunk matching more of them scores higher. Words on Oracle Text's default stoplist are left
  out, because they aren't indexed; when nothing is left, only the semantic leg runs.
- Filters are SQL with numbered binds (`workspace_id IN (:b0, :b1)`, `issued_on >= :b2`). The
  table name can't be bound, so it is checked against `[A-Za-z][A-Za-z0-9_]*` before it reaches
  any SQL.
- Errors from the driver become `VectorStoreUnavailableError` (the API's 503). The original names
  the host, so it goes to the log only. With `VECTOR_BACKEND=oracle`, warm-up and `/ready` load no
  keyword model at all: Oracle Text tokenises in the database.

**What the optimizer does with the IVF index**

A probe in CI on the same container (random 384-d vectors, 5 workspaces, statistics gathered):

| Rows | Semantic leg, one workspace | Plan | Approx top 40 vs exact |
|---:|---|---|---|
| 300 | p50 0.3 ms | `TABLE ACCESS FULL` + sort: the index is skipped, the search is exact | same |
| 20,000 | p50 11 ms, p95 16 ms | IVF: centroids, then the closest partitions, joined back by rowid | 40 of 40 |

So `FETCH APPROX` is a hint, not a promise of approximation: on a small table Oracle scans
everything, which is why the contract suite gets exact results. The keyword leg used the Oracle
Text domain index together with the workspace index (a `BITMAP AND`) at both sizes. It took 44 ms
at 20,000 rows, because the probe's text came from a 12-word vocabulary and nearly every row
matched; with real text, far fewer rows match a term.

**Lessons learned**

- `gvenzl/oracle-free:slim` (the compose file's first choice) has no Oracle Text. The error
  appears only when the `CONTEXT` index is created, so the schema tests check index types.
- `python-oracledb` raises `DPY-4008` when a bind passed in has no placeholder in the statement
  (the probe hit it). Filters are built with a `Binds` object that adds a value and its numbered
  placeholder together, so the SQL text and the bind dict can't drift apart.
- No bug in `oracledb` or an integration turned up, so there is no upstream issue to file.

**Oracle's built-in hybrid vector index (not used)**

23ai and 26ai can build a hybrid vector index (`CREATE HYBRID VECTOR INDEX`, queried through
`DBMS_HYBRID_VECTOR.SEARCH`) that keeps the text index and the vectors together and fuses them in
the database. It computes the vectors itself, with an embedding model loaded into the database
(ONNX, through `DBMS_VECTOR`). TaxLens computes one BGE vector per chunk in the app and shares it
with every backend, so using it would mean a second copy of the model inside Oracle and vectors
that might not match the other backends. The Python RRF keeps the three backends comparable; the
built-in index is worth a try if Oracle becomes the only backend.

**Pinecone vs Qdrant vs Oracle**

| | Pinecone (primary) | Qdrant | Oracle Database Free |
|---|---|---|---|
| Keyword side | SPLADE, in the app | BM25 in the app, IDF on the server | Oracle Text, in the database |
| Fusion | `alpha` weighting; RRF for the section boost | RRF on the server | RRF in Python (`fusion.rrf_fuse`) |
| Tenancy | A namespace per workspace | A tenant payload index + filter | A `WHERE` on an indexed column |
| Consistency | Eventual | `wait=True` | Committed = visible (text index syncs on commit) |
| Memory for the keyword side | ~1 GB (SPLADE) | A few MB | None in the app |
| Cost | Starter plan | Free locally | Free (Database Free: 2 CPUs, 2 GB RAM, 12 GB of user data) |

### Benchmark (built on day 27)

`eval/benchmark_backends.py` indexes the CI corpus into each backend, scores the CI subset through
the app's retrieval step and times 200 searches; CI's `benchmark` workflow runs it on real Qdrant
and Oracle servers. Write-up, setup and caveats: [docs/experiments/backends.md](experiments/backends.md).

<!-- rendered by: uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json -->
| Backend | hit@5 | MRR | citation precision | answer correctness | p50 search ms | p95 search ms | index time (1,600 chunks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qdrant | 0.879 | 0.727 | – | – | 3.2 | 3.8 | 0.7 s |
| oracle | 0.849 | 0.707 | – | – | 4.4 | 10.1 | 1.5 s |
<!-- end rendered -->

The Pinecone row needs the key, and the answer columns need the LLM keys (`--full`), issue #29.
At 1,600 chunks the two measured backends tie on retrieval (one question apart) and are both
fast on the same machine; Oracle has the longer latency tail, consistent with its extra round
trips. Any bug you find while building these backends (in a client library, LlamaIndex or
LangChain integration) is a good candidate for an upstream issue or PR.

## 9.2 Alternative LLMs

Gemini, Groq gpt-oss and Ollama-Llama are already wired up from week 1. For the extension, run
**E6** from [Evaluation § 6.4](06-evaluation.md) and publish the quality/latency/cost table.
The runner is `eval/compare_llms.py` (day 27): the same retrieved chunks for every model, no
fallback, one judge from a third family. Method, decision rules and results (pending the keys):
[docs/experiments/E6-llms.md](experiments/E6-llms.md).
Optionally add one more provider branch in `llm/providers.py` (OpenAI or Anthropic Claude) to show
that the factory really is swappable.

## 9.3 MCP server

`taxlens/mcp_server/server.py` exposes TaxLens to any MCP client, including your Hermes agent.

**Design rule:** the MCP server is a **thin client of the REST API**. It authenticates with a
service account's token, so auth, workspace checks, PII masking, rate limits and audit logging all
still apply. There is no second path into the data.

| Tool | API call | Scope | Arguments |
|------|----------|-------|-----------|
| `ask_tax_question` | `POST /ask` | `ask` | `question`, `act` (one of the corpus's three Acts) |
| `redact_pii` | `POST /redact` | `redact` | `text`, `mode` |
| `compute_income_tax` | `POST /calculate` (no LLM) | `ask` | `gross_income`, `regime`, `tax_year`, `is_salaried`, `deductions` |
| `review_document` | `POST /review` | `review` | `document_id` (already ingested), `focus` |

Each tool returns the API's JSON as structured content. A failure is an error result
(`is_error: true`) with one line the agent can act on, never a traceback:

```text
Error executing tool ask_tax_question: rate_limited (HTTP 429): Too many requests; try again later. Retry after 12 seconds [request_id: 7c1f...]
```

Besides the API's own codes there are `api_unreachable`, `timeout` (180 s), `bad_response` and
`http_error` (the answer didn't come from TaxLens, e.g. a proxy's error page) and `no_workspace`.

### Set it up

1. **A service user**, member of the one workspace the agent may use. The script prints the
   workspace id when it creates the workspace; for an existing one, get it with
   `uv run python -c "from scripts.create_user import workspace_id_for as f; print(f('Client A'))"`.
   Leave `--workspace` out for the public corpus only.

   ```powershell
   uv run python -m scripts.create_user --email mcp@example.com --service --workspace "Client A"
   ```

2. **A service token.** It lists the workspaces the user belongs to *now*, so issue it after step 1.
   It is signed with `JWT_SECRET`, which must be the API's own and at least 32 bytes long.

   ```powershell
   uv run python -m scripts.issue_token --email mcp@example.com --scope ask --scope redact --scope review --days 90
   ```

   A login token (`POST /auth/token`) works too, but expires after `JWT_EXPIRE_MINUTES` (60).
   To revoke a token early, deactivate the user: every request checks.

3. **The client config.** The client starts the server as a subprocess. Most clients use this JSON
   shape; Hermes has its own ([example](examples/hermes-taxlens.md)):

   ```json
   {
     "mcpServers": {
       "taxlens": {
         "command": "uv",
         "args": ["--directory", "E:/TaxLens", "run", "python", "-m", "taxlens.mcp_server.server"],
         "env": {
           "TAXLENS_API_URL": "http://localhost:8000",
           "TAXLENS_SERVICE_TOKEN": "<the token from step 2>",
           "TAXLENS_WORKSPACE_ID": "<the workspace id from step 1; leave out for public only>"
         }
       }
     }
   }
   ```

   The token is a password: keep this file out of git. The same names work in `.env`. Use an
   `https://` URL for an API on another machine, since the token goes with every request.

To try the tools by hand with the API running, use the MCP Inspector (it needs Node.js). It doesn't
pass the shell's variables on to the server, so give them with `-e`, or put them in `.env`:

```powershell
npx @modelcontextprotocol/inspector -e TAXLENS_SERVICE_TOKEN=$token uv run python -m taxlens.mcp_server.server
# without the browser UI
npx @modelcontextprotocol/inspector --cli -e TAXLENS_SERVICE_TOKEN=$token uv run python -m taxlens.mcp_server.server `
  --method tools/call --tool-name compute_income_tax --tool-arg gross_income=1400000
```

### SDK version

The server uses the `mcp` SDK **2.x** (locked at 2.3.0). Most examples online are for 1.x:

| 1.x | 2.x |
|-----|-----|
| `from mcp.server.fastmcp import FastMCP` | `from mcp.server import MCPServer` |
| any exception's text reaches the model | only `ToolError`'s does; others become a generic message |
| `result.isError`, `structuredContent` | `result.is_error`, `structured_content` (the wire format is unchanged) |
| in-memory test helpers | `async with Client(server) as client:` |

### stdio or streamable HTTP

| | stdio (default) | streamable HTTP (day 29) |
|---|---|---|
| Runs as | a subprocess of the client, on the same machine | a service that remote clients connect to |
| Who can call it | whoever can start the process | whoever has `MCP_AUTH_TOKEN` |
| Authentication | none of its own; the service token protects the API | a bearer token on every request, on top of the service token |

Everyone who reaches the server acts as its service user, so HTTP has no open mode: without an
`MCP_AUTH_TOKEN` of at least 32 bytes the server doesn't start, and a request without it gets a
401 before the MCP code runs. Clients never see the service token.

```powershell
$env:MCP_TRANSPORT = "streamable-http"
$env:MCP_AUTH_TOKEN = uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
uv run python -m taxlens.mcp_server.server     # http://127.0.0.1:8090/mcp (MCP_HOST, MCP_PORT)
```

Or put both tokens in `.env` and run `docker compose --profile mcp up -d`. Things to know:

- **TLS.** The server speaks plain HTTP, and compose publishes it on localhost only. Before another
  machine connects, put a TLS proxy in front, or the token crosses the network readable.
- **Host header.** On a loopback `MCP_HOST` the SDK accepts only localhost `Host` headers (against
  DNS rebinding). A proxy must forward to it with one, or `MCP_HOST` must be a real address.
- **One token, one user.** Two teams that may see different workspaces need two servers.
- It is stateless (no MCP sessions), so it can be restarted or replicated freely.

It is a plain shared secret and not the SDK's OAuth support, which needs an authorization server.
Clients that only do OAuth can't connect.

A worked example: [TaxLens from a Hermes agent](examples/hermes-taxlens.md).

Tests (`tests/unit/test_mcp_server.py`): every tool goes through a real MCP client session against
`httpx.MockTransport` (headers, payloads, error mapping), then against the real app in process, and
once as a stdio subprocess. Over HTTP: wrong and missing tokens on any path, a full client session,
and no start without a token.
