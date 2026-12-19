# Vector backend benchmark — Pinecone vs Qdrant vs Oracle

One `VectorStore` interface, three databases, the same corpus, questions and timings.

> **Status: Qdrant and Oracle measured, Pinecone pending.** The numbers below come from
> `eval/benchmarks/backends.json`, written by CI's `benchmark` workflow
> ([run 50486293158](https://github.com/Sam15b/TaxLens/actions/runs/50486293158), 2026-12-19).
> The Pinecone row needs `PINECONE_API_KEY` (issue #29), and citation precision and answer
> correctness need the LLM keys (`--full`). Nothing here is estimated.

## Results

<!-- rendered by: uv run python -m eval.benchmark_backends --render eval/benchmarks/backends.json -->
| Backend | hit@5 | MRR | citation precision | answer correctness | p50 search ms | p95 search ms | index time (1,600 chunks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qdrant | 0.879 | 0.727 | – | – | 3.2 | 3.8 | 0.7 s |
| oracle | 0.849 | 0.707 | – | – | 4.4 | 10.1 | 1.5 s |
<!-- end rendered -->

For reference, the in-memory index that ranks like the Pinecone one (BGE + SPLADE, `alpha = 0.5`,
RRF section boost; the README's quality gate section) scores hit@5 **0.909** on the same corpus and
subset. It is a stand-in for Pinecone's ranking, not a measurement of Pinecone, so it has no
latency or index time.

Per category (hit@5, with the number of scored questions):

| Backend | act_section (9) | act_mapping (10) | gst_notification (12) | multi_hop (2) | hit@8, all (33) |
|---|---:|---:|---:|---:|---:|
| qdrant | 0.889 | 0.900 | 0.833 | 1.000 | 0.909 |
| oracle | 0.778 | 0.900 | 0.833 | 1.000 | 0.909 |

## Setup

- **Corpus:** the CI corpus, 11 documents and 1,600 chunks (the Income-tax Act, 2025, the CGST
  Act and 9 GST notifications). Every backend gets the same chunks with the same BGE vectors,
  computed once. The keyword side is each backend's own: BM25 in the app with IDF on the server
  (Qdrant), Oracle Text in the database (Oracle), SPLADE in the app (Pinecone).
- **Questions:** the CI subset, 41 questions. 33 of them name expected sources and are scored for
  retrieval; the calculator and out-of-scope questions have none, but they are still searched in
  the timing loop.
- **Retrieval:** the app's own `qa.retrieve` and each store's `hybrid_search`, `k = 8`, section
  boost on.
- **Index time:** one `upsert` per document, as `scripts/seed_index.py` does, until every chunk is
  searchable. It includes the backend's keyword side (BM25 encoding for Qdrant, the Oracle Text
  index syncing on commit) but not the shared dense vectors.
- **Latency:** 20 untimed searches, then 200 timed ones, one at a time, cycling through the
  questions. The query vectors are computed beforehand, so the time is the store's: its own
  keyword-side query encoding, the round trips and the search.
- **Machine:** a GitHub-hosted `ubuntu-latest` runner (4 vCPUs). Qdrant 1.20.4 and Oracle Database
  Free 23.26.4 run as service containers on the same VM, reached over localhost. Each backend
  writes to a throwaway collection or table, deleted afterwards.

## What it shows

- **Retrieval quality is a tie at this size.** Qdrant finds a right source in the top 5 for 29 of
  the 33 questions, Oracle for 28, the Pinecone-equivalent index for 30. Each step is one question,
  which is within the noise of a 33-question set. Both measured backends have a right source in
  the top 8, the chunks the LLM sees, for the same 30 questions. They differ in the order within
  those 8 (MRR 0.727 vs 0.707), not in what they find.
- **Oracle is the only one under the gate's 0.85 floor, by one question.** The difference is in
  `act_section` (7 of 9 vs 8 of 9). Qdrant's BM25 and Oracle Text tokenise and score words
  differently (Oracle's query is `ACCUM` over literal terms, with no stemming), which is the first
  place to look. Fusion is the same RRF (`k = 60`) in both.
- **Both are fast when local; Oracle has the longer tail.** The medians are 3–4 ms. Oracle's p95
  is 10 ms against Qdrant's 4 ms. Qdrant answers a search in one `query_points` call, with the
  fusion on the server. Oracle runs separate statements: the semantic leg, the keyword leg and the
  row fetch, plus two more legs when the question names a section (13 of the 41 questions). More statements mean more round trips, which fits the longer tail; the benchmark
  doesn't time the statements one by one.
- **Indexing 1,600 chunks takes about a second either way:** 0.7 s for Qdrant (about 2,300
  chunks/s, BM25 encoding included) and 1.5 s for Oracle (about 1,000 chunks/s, `MERGE` in batches
  of 100 and the text index syncing on each commit). At this size, parsing the PDFs and computing
  the dense vectors costs far more than any backend's write: about two minutes on the same runner.

## Caveats

- **Pinecone is over the network, the others aren't.** When its row is measured, its latency
  includes a round trip from the runner to Pinecone's `us-east-1` region, and its index time the
  wait for eventual consistency. Qdrant and Oracle here are the best case, on the same machine. In
  a real deployment they would be another container or service away, and that network hop adds
  to every search.
- **1,600 chunks is small enough for exact search.** Both measured stores probably searched every
  vector here: Qdrant builds no HNSW graph for a collection this small (below its indexing
  threshold), and the day-26 probe saw Oracle scan the whole table at 300 rows and use the IVF
  index at 20,000. So these numbers say nothing about approximate-search recall or about scaling.
  A larger corpus is the next benchmark.
- **Runs vary; compare rows from the same run.** A second run on the same code
  ([run 50487143929](https://github.com/Sam15b/TaxLens/actions/runs/50487143929)) gave the same
  hit@5 for both, MRR 0.742 (Qdrant) and 0.709 (Oracle), p50/p95 5.2/6.5 ms and 7.6/14.5 ms, and
  index times of 1.2 s and 2.2 s. Shared runners differ in speed, so every latency moved by about
  60% while the order held: Qdrant faster, Oracle with the longer tail. Qdrant's MRR moving with
  the same hit@5 means near-tied results can swap places between runs. Read absolute milliseconds
  as this runner's, and a one-question difference in the scores as a tie.

## Reproduce it

```powershell
uv sync --extra extensions
docker compose --profile qdrant --profile oracle up -d qdrant oracle
uv run python -m scripts.download_sources --subset ci --dest data/eval_corpus
uv run python -m eval.benchmark_backends --backends qdrant oracle   # writes eval/benchmarks/backends.json
uv run python -m eval.benchmark_backends --backends pinecone --merge   # adds the Pinecone row
```

`--backends qdrant-local` needs no server at all (Qdrant's in-process mode, a reference point). In
CI, the `benchmark` workflow runs on PRs that change retrieval code and by hand from the Actions
tab; its report is an artifact. To publish new numbers, commit that file and re-render this table.
