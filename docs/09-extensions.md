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
        case "oracle":
            from taxlens.retrieval.oracle_store import OracleStore
            return OracleStore(settings.oracle_dsn, settings.oracle_user,
                               settings.oracle_password.get_secret_value())
    raise ValueError(settings.vector_backend)
```

### Contract tests: the same tests for every backend

```python
# tests/integration/test_vector_store_contract.py
import pytest
from taxlens.retrieval.base import SearchFilters

# The real list is VECTOR_BACKENDS in tests/conftest.py: "qdrant-local" (in-process, every run),
# "qdrant" (-m qdrant, a server) and "pinecone" (-m integration, needs the key).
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

### Oracle sketch

```sql
-- run once as the app user
CREATE TABLE chunks (
  id            VARCHAR2(36) PRIMARY KEY,
  workspace_id  VARCHAR2(36) NOT NULL,
  document_id   VARCHAR2(36) NOT NULL,
  content       CLOB NOT NULL,
  embedding     VECTOR(384, FLOAT32) NOT NULL,
  doc_type      VARCHAR2(30),
  act           VARCHAR2(100),
  section       VARCHAR2(30),
  circular_no   VARCHAR2(30),
  issued_on     DATE,
  page          NUMBER,
  suspicious    NUMBER(1) DEFAULT 0
);
CREATE VECTOR INDEX chunks_vec_idx ON chunks (embedding)
  ORGANIZATION NEIGHBOR PARTITIONS DISTANCE COSINE;          -- IVF; HNSW needs VECTOR_MEMORY_SIZE
CREATE INDEX chunks_txt_idx ON chunks (content) INDEXTYPE IS CTXSYS.CONTEXT
  PARAMETERS ('SYNC (ON COMMIT)');
```

```python
# taxlens/retrieval/oracle_store.py (key parts)
import array
import oracledb
from taxlens.retrieval.fusion import rrf_fuse

SEMANTIC = """
SELECT id FROM chunks
WHERE workspace_id IN (SELECT column_value FROM TABLE(:ws)) AND suspicious = 0
ORDER BY VECTOR_DISTANCE(embedding, :qvec, COSINE)
FETCH APPROX FIRST 40 ROWS ONLY"""

KEYWORD = """
SELECT id FROM chunks
WHERE workspace_id IN (SELECT column_value FROM TABLE(:ws)) AND suspicious = 0
  AND CONTAINS(content, :q, 1) > 0
ORDER BY SCORE(1) DESC
FETCH FIRST 40 ROWS ONLY"""

class OracleStore:
    def __init__(self, dsn, user, password):
        self.pool = oracledb.create_pool(user=user, password=password, dsn=dsn, min=1, max=4)

    def hybrid_search(self, *, query_text, query_vector, workspace_ids, k=8, filters=None):
        qvec = array.array("f", query_vector)            # python-oracledb binds this to VECTOR
        with self.pool.acquire() as conn, conn.cursor() as cur:
            ws = conn.gettype("SYS.ODCIVARCHAR2LIST").newobject(list(workspace_ids))
            sem = [r[0] for r in cur.execute(SEMANTIC, ws=ws, qvec=qvec)]
            kw = [r[0] for r in cur.execute(KEYWORD, ws=ws, q=to_oracle_text_query(query_text))]
            fused = rrf_fuse(sem, kw)[:k]
            return self._load_hits(cur, fused)
```

`to_oracle_text_query` must escape Oracle Text operators. Wrap each term in `{}` and join them
with `ACCUM`. Newer Oracle releases (23ai / 26ai) also offer a built-in **hybrid vector index**
(`DBMS_HYBRID_VECTOR`). Compare it with your Python RRF in the benchmark. Add the driver with
`uv add oracledb` (thin mode, so no Oracle client install is needed).

### Benchmark table for the README

| Backend | hit@5 | citation precision | answer correctness | p50 search ms | p95 search ms | index time (100 docs) |
|---------|------:|-------------------:|-------------------:|--------------:|--------------:|----------------------:|
| Pinecone | | | | | | |
| Qdrant | | | | | | |
| Oracle | | | | | | |

Fill it from `uv run python -m eval.run_eval --subset all` with `VECTOR_BACKEND` switched each run.
Any bug you find while building these backends (in a client library, LlamaIndex or LangChain
integration) is a good candidate for an upstream issue or PR.

## 9.2 Alternative LLMs

Gemini, Groq-Llama and Ollama-Llama are already wired up from week 1. For the extension, run
**E6** from [Evaluation § 6.4](06-evaluation.md) and publish the quality/latency/cost table.
Optionally add one more provider branch in `llm/providers.py` (OpenAI or Anthropic Claude) to show
that the factory really is swappable.

## 9.3 MCP server

Expose TaxLens to any MCP client, including your Hermes agent.

**Design rule:** the MCP server is a **thin client of the REST API**. It authenticates with a
service account JWT, so auth, workspace checks, PII masking and audit logging all still apply.
There is no second path into the data.

```python
# taxlens/mcp_server/server.py
import os
import httpx
from mcp.server.fastmcp import FastMCP

API = os.environ.get("TAXLENS_API_URL", "http://localhost:8000")
TOKEN = os.environ["TAXLENS_SERVICE_TOKEN"]
WORKSPACE = os.environ["TAXLENS_WORKSPACE_ID"]

mcp = FastMCP("taxlens")

def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=API, timeout=60, headers={
        "Authorization": f"Bearer {TOKEN}", "X-Workspace-Id": WORKSPACE})

@mcp.tool()
async def ask_tax_question(question: str, act: str | None = None) -> dict:
    """Answer a question about Indian tax law (Income-tax Acts 1961/2025, CBDT circulars,
    GST notifications). Returns an answer with citations [S1].. and their sources."""
    body = {"question": question, "filters": {"act": act} if act else None}
    async with _client() as c:
        r = await c.post("/ask", json=body)
        r.raise_for_status()
        return r.json()

@mcp.tool()
async def redact_pii(text: str) -> dict:
    """Mask Indian PII (PAN, Aadhaar, GSTIN, phone, names) in text. No LLM involved."""
    async with _client() as c:
        r = await c.post("/redact", json={"text": text})
        r.raise_for_status()
        return r.json()

@mcp.tool()
async def compute_income_tax(gross_income: float, regime: str = "new",
                             tax_year: str = "2025-26", is_salaried: bool = True) -> dict:
    """Compute Indian income tax deterministically from versioned slab rules."""
    q = f"Compute tax: gross income {gross_income}, {regime} regime, tax year {tax_year}, " \
        f"{'salaried' if is_salaried else 'not salaried'}"
    async with _client() as c:
        r = await c.post("/ask", json={"question": q})
        r.raise_for_status()
        return r.json()

@mcp.tool()
async def review_document(document_id: str, focus: str | None = None) -> dict:
    """Review an already-ingested client document and return findings with citations."""
    async with _client() as c:
        r = await c.post("/review", json={"document_id": document_id, "focus": focus})
        r.raise_for_status()
        return r.json()

if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio")      # stdio | streamable-http
    mcp.run(transport=transport)
```

`compute_income_tax` currently goes through `/ask` routing. A cleaner option is a dedicated
`POST /calculate` endpoint that takes `TaxInput` directly; add it if Hermes uses the tool often.

Running it:

```powershell
# local, stdio (most MCP clients launch it as a subprocess)
uv run python -m taxlens.mcp_server.server

# inspect / debug the tools interactively
uv run mcp dev taxlens/mcp_server/server.py
```

Generic MCP client config (adapt it to your Hermes agent's config format):

```json
{
  "mcpServers": {
    "taxlens": {
      "command": "uv",
      "args": ["--directory", "E:/TaxLens", "run", "python", "-m", "taxlens.mcp_server.server"],
      "env": {
        "TAXLENS_API_URL": "http://localhost:8000",
        "TAXLENS_SERVICE_TOKEN": "<POST /auth/token as the user made with scripts/create_user.py --service>",
        "TAXLENS_WORKSPACE_ID": "<workspace uuid>"
      }
    }
  }
}
```

Tokens expire after `JWT_EXPIRE_MINUTES` (60 by default), so a long-running server should log in
again as the service user rather than rely on one pasted token.

For remote use, run it with `MCP_TRANSPORT=streamable-http` as another Container App behind
authentication. Never expose an unauthenticated MCP endpoint.

Tests: unit-test each tool with `httpx.MockTransport`. Then add one end-to-end test that starts the
API (TestClient) and calls the tools through an MCP client session.
