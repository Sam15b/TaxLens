# E1 — Hybrid alpha sweep (and E1b: section boost off)

**Question:** how much weight should the dense (BGE) side get against the sparse (SPLADE) side?
`score = alpha·dense + (1 − alpha)·sparse` on the Pinecone `dotproduct` index, so `alpha = 1` is
dense only and `alpha = 0` is sparse (keyword) only. E1b repeats the sweep with the section-boost
query off, to see what the RRF boost adds on questions that name a section.

> **Status: harness built, results pending.** The first local run (2026-11-29) was stopped
> before it finished embedding the corpus because the machine ran low on memory, so no numbers
> are recorded yet. The tables below are filled in from `var/experiments/E1-*.json` once the
> run completes. Nothing here is estimated.

## Setup

| | |
|---|---|
| Golden set | v1, all 100 questions; retrieval metrics score the 82 answerable ones with expected sources |
| Corpus | the 17 sources in `data/sources.yaml`, chunk size 512 / overlap 64, contextual header on |
| Models | `BAAI/bge-small-en-v1.5` (dense), `prithivida/Splade_PP_en_v1` (sparse), both local |
| Store | `HybridMemoryStore`: the same score and RRF section boost as `PineconeStore`, exact search |
| k | 8 |
| Metrics | hit@5, MRR, hit@k (any expected source in the k chunks the LLM sees), hit@5 by category |

```powershell
uv run python -m eval.experiments E1 E1b                  # local, free: no keys, no LLM calls
# live, once the keys are in .env (each variant is a LangSmith experiment):
uv run python -m eval.experiments E1 E1b --backend pinecone --full --langsmith --subset ci
```

The local run embeds the corpus once (several minutes and a few GB of RAM for SPLADE) and caches
it in `var/experiments/index-c512.json`. Close other heavy apps before the first run.

## Results — E1 (section boost on)

| variant | hit@5 | MRR | hit@k | citation precision | hit@5 act_section | hit@5 act_mapping | hit@5 circular | hit@5 gst_notification | hit@5 multi_hop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| α = 1.0 (dense only) | pending | | | | | | | | |
| α = 0.7 | pending | | | | | | | | |
| α = 0.5 (current) | pending | | | | | | | | |
| α = 0.3 | pending | | | | | | | | |
| α = 0.0 (sparse only) | pending | | | | | | | | |

## Results — E1b (section boost off)

| variant | hit@5 | MRR | hit@k | hit@5 act_section | hit@5 act_mapping | hit@5 circular | hit@5 gst_notification | hit@5 multi_hop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| α = 1.0 | pending | | | | | | | |
| α = 0.7 | pending | | | | | | | |
| α = 0.5 | pending | | | | | | | |
| α = 0.3 | pending | | | | | | | |
| α = 0.0 | pending | | | | | | | |

Citation precision needs the answer model, so it comes from the `--backend pinecone --full` run.

## What to look for

- **Hypothesis** (docs/06-evaluation.md § 6.4): mid values win, and sparse-heavy settings help
  section and circular questions, whose wording ("section 194J", "Circular No. 3/2025") is
  exact-match vocabulary.
- **E1 vs E1b** on `act_section`: the gap is what the section boost is worth.
- **Decision rule:** pick the alpha with the best overall hit@5. If two are within one question,
  prefer the one with the better MRR, then the one closer to 0.5.

## Conclusion

_Pending the run. Fill in one sentence:_ "alpha = X, because it gave +Y hit@5 on section questions
over dense-only without losing circulars."
