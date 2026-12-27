# E8 — Reranking

**Question:** is it worth letting a cross-encoder reorder the top 20 candidates before the best 8 go to
the LLM?

> **Decision: off by default (`RERANK=none`).** Both rerankers put right sources higher, but the gain
> in hit@5 is 1 or 2 questions out of 33, and it costs 3 to 21 seconds per question on the one CPU the
> API runs on. The model Pinecone hosts might give the better ranking without that wait; that run
> needs the key ([#29](https://github.com/Sam15b/TaxLens/issues/29)).

## Results

Measured 2026-12-27 in CI ([run 52140078654](https://github.com/Sam15b/TaxLens/actions/runs/52140078654)).
The scores were identical in both jobs of the run; only the latency depends on the threads.

| variant | hit@5 | MRR | hit@8 | p50, 1 thread | p50, 4 threads |
|---|---:|---:|---:|---:|---:|
| none (current) | 0.909 (30/33) | 0.723 | 0.939 (31/33) | 4 ms | 4 ms |
| `Xenova/ms-marco-MiniLM-L-6-v2`, 80 MB | 0.970 (32/33) | 0.788 | 0.970 (32/33) | 2.8 s | 1.3 s |
| `BAAI/bge-reranker-v2-m3` int8, 570 MB | 0.939 (31/33) | 0.855 | 0.970 (32/33) | 20.8 s | 12.4 s |

MRR by category (number of scored questions):

| variant | act_section (9) | act_mapping (10) | gst_notification (12) | multi_hop (2) |
|---|---:|---:|---:|---:|
| none | 0.889 | 0.596 | 0.778 | 0.292 |
| MiniLM | 0.889 | 0.733 | 0.819 | 0.417 |
| bge-reranker-v2-m3 | 1.000 | 0.739 | 0.861 | 0.750 |

## Reading it

- **The order improves more than the recall.** MRR rises clearly with the larger model, but the LLM
  sees all 8 chunks whatever their order, and there only one more question gets a right source (31 →
  32). Whether the better order gives better *answers* needs the LLM run.
- **The sample is small.** One question is 3 points. MiniLM's two extra questions, and the fact that
  it beats the larger model on hit@5 but not on MRR, may be chance.
- **The hard questions gain most:** `act_mapping` (an old section number asked of the new Act) and
  `multi_hop`.
- **The CPU is the problem.** The deployed API has one. MiniLM would add about 3 s to every question.

## When to turn it on

`RERANK=local` where 1 to 3 s doesn't matter, such as an overnight batch. `RERANK=pinecone` is worth
trying first once the key exists: the plan for that run is to switch it on if hit@5 *and* answer
correctness improve on the full golden set with less than a second added. Mind the quota: the Starter
plan allows 500 rerank requests a month (read in Pinecone's docs on 2026-12-27), which is about 16
questions a day, and over it questions silently get the normal order.

## Setup

- The CI corpus (1,600 chunks) and the CI subset: 41 questions, 33 with expected sources. `alpha` 0.5,
  section boost on, `k` 8, 20 candidates.
- First stage: `HybridMemoryStore`, which ranks like the Pinecone index but searches exactly.
- The int8 `bge-reranker-v2-m3` stands in for the model Pinecone hosts under that name. It is a
  quantised copy, so expect similar scores, not equal ones, and nothing about Pinecone's latency.
- Latency is per question, one at a time, on an Intel Xeon Platinum 8573C runner, with the query's own
  vectors already computed. So `none` is the in-memory search alone; a real Pinecone search adds the
  network.
- In an experiment a failing reranker stops the run. In the app it falls back to the search order.

```powershell
uv run python -m scripts.download_sources --subset ci --dest data/eval_corpus
$env:EMBEDDING_THREADS = 1      # as in the deployed API
uv run python -m eval.experiments E8 --raw data/eval_corpus --subset ci
```

The first run embeds the corpus (8 minutes on the runner). With `PINECONE_API_KEY` set, a fourth row
for the hosted model is added; it uses one request per question.
