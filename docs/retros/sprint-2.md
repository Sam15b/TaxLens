# Sprint 2 review and retro: router, calculator, golden set, tracing, eval gate

**Dates:** 2026-11-09 → 2026-11-29 · **Goal:** retrieval and answer quality are measured, not
guessed: a golden set, evaluators, an eval gate and tracing, with retrieval settings chosen from
experiments.

## What shipped

| Day | Area | Delivered |
|----:|------|-----------|
| 7 | Agent | Full `TaxLensState`, a structured-output router (qa / calc / refuse), a citation retry loop with a NOT_FOUND exit, pass-through guards, every graph path tested |
| 8 | Calculator | Deterministic FY 2025-26 tax calculator from YAML rules (slabs, 87A rebate with marginal relief, cess), 27 boundary and oracle cases; the calc node only lets the LLM extract inputs |
| 9 | Golden set | 55 source-verified questions (Act sections, old→new Act mappings, CBDT circulars) and a schema validator |
| 10 | Golden set + evals | 45 more questions (GST, calc, multi-hop, out-of-scope) for 100 in all; deterministic evaluators, an LLM judge from a different provider, a local eval runner |
| 11 | Observability | Phoenix tracing (a span per graph node, `trace_id` + `X-Request-Id` in responses), LangSmith dataset upload and experiments, a threshold gate with floors and regression limits |
| 12 | Experiments | Chunk size, header and section boost as settings; `HybridMemoryStore`, which scores exactly like the Pinecone index offline; the E1–E4 experiment runner; experiment write-ups and the README results table |

## Demo

Planned: `/ask` on a calc question (the breakdown in the response), a cited QA answer, and its
Phoenix trace.

> **Pending:** the demo video, the Phoenix screenshot and every live number need the API keys
> (`PINECONE_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`, `LANGSMITH_API_KEY`). All paths are
> covered by tests with fakes.

## Metrics

| What | Value |
|------|-------|
| Golden set | 100 questions (v1), 41 in the CI subset, 82 scored on retrieval |
| Eval baseline (`eval/baseline.json`) | not recorded: needs a full run with keys |
| E1–E4 results | not recorded: the first offline run was stopped by low memory |
| Unit tests | 392 passing (235 at the end of Sprint 1) |

There are no quality numbers to report yet, and none are estimated. That is the main miss of
the sprint (see below).

## What surprised us

- **The keys slipped again.** Sprint 1's retro said "set up external accounts on day 1". It
  didn't happen, so a sprint whose goal was *measurement* closed with the measuring tools built
  and tested but never run live.
- **Embedding the corpus offline is heavier than expected.** SPLADE over the full corpus took
  more memory than the laptop had free with everything else open, and the run was stopped. The
  experiment runner now caches each embedded corpus variant, so this cost is paid once per
  variant.
- **k needs its own metric.** hit@5 can't see past rank 5, so E4 (k = 4/8/12) would look flat.
  The runner adds hit@k (recall into the prompt).

## Keep / change / try

- **Keep:** one evaluator signature for the local runner and LangSmith. The same functions score
  both, so an offline result and a LangSmith experiment are comparable.
- **Keep:** source-verifying every golden answer. It took longer than writing questions from
  memory, but the eval only means something if the answers are right.
- **Change:** get the keys in before Sprint 3 starts. The live runs are now an issue of their own
  and block the README numbers.
- **Change:** run heavy offline jobs (corpus embedding) on their own, with nothing else heavy
  open, or start with the CI corpus (`--subset ci` sources) to keep memory down.
- **Try:** a smaller first pass, E1 on the CI subset only, so the first numbers land quickly and
  the full set confirms them.

## Velocity

- 6 sprint days, 32 commits (excluding merges), 157 more unit tests.
- Every planned feature commit landed. The live-run steps did not: the day-10 baseline, the day-11
  live trace and LangSmith upload, and the day-12 experiment runs and default changes. Day 12's
  commit 3 ("apply best defaults from experiments") was not made because there are no results
  to justify a change.

## Carry-over into Sprint 3

One issue for the live runs (keys → seed → baseline → E1–E4 → defaults → screenshot → demo), and
one issue per Sprint 3 day:

| Day | Issue |
|----:|-------|
| 13 | PII masking and `POST /redact` |
| 14 | Guards, prompt injection, trace-leak test |
| 15 | Auth: users, JWT, scopes |
| 16 | Workspace isolation and audit log |
| 17 | Blob, queue, `/ingest`, worker, `/review` |
| 18 | Docker, Cosmos repository, Sprint 3 demo |

The calculator stretch issues (#10 surcharge, #11 special-rate income) stay open.
