# Sprint 5 review and retro: extensions and v1.0.0

**Dates:** 2026-12-16 → 2026-12-27 · **Goal:** three vector backends behind one interface, TaxLens as a
tool for AI agents, and a repository that explains itself.

## What shipped

| Day | Area | Delivered |
|----:|------|-----------|
| 25 | Qdrant | Dense + BM25 with fusion on the server; the vector-store contract suite |
| 26 | Oracle | Oracle Database Free: AI Vector Search + Oracle Text, on the same suite |
| 27 | Benchmarks | Both backends measured on real servers in CI; the LLM comparison runner (E6) |
| 28 | MCP | Four tools over stdio, `POST /calculate` |
| 29 | MCP, reranking | The same tools over HTTP with their own token; optional reranking, measured (E8) |
| 30 | Release | README, architecture and decision log brought in line with the code, limitations, changelog, version 1.0.0 |

## Numbers

| What | Value |
|---|---|
| Backends, CI subset | Qdrant hit@5 0.879, p50 3.2 ms · Oracle 0.849, p50 4.4 ms |
| Reranking (E8) | hit@5 0.909 → 0.970 with MiniLM for 2.8 s a question on one CPU: left off |
| Tests run by default | 1,316 passing (1,116 at the end of Sprint 4) |
| Cost | ₹0 |

## What is not done

- The Hermes run, its transcript, and the tool descriptions it would improve (day 29, commit 3).
- The Pinecone row of the benchmark, E6, and E8 with the hosted reranker: they need the keys.
- The demo video, the GIF, the screenshots and PNG exports of the diagrams (the docs use Mermaid, which
  GitHub renders).
- The live URL. All of it is on [#29](https://github.com/Sam15b/TaxLens/issues/29).

## What surprised us

- **The real database was different from the slim one.** Oracle's `-slim` image has no Oracle Text, which
  only a run on the real database showed.
- **A graceful fallback can ruin an experiment.** A reranker that failed would have been scored with the
  normal order under its own name. The app falls back; the experiment runner now stops.
- **Better ranking didn't mean a better default.** The strongest reranker has the best MRR and takes
  20 seconds.

## Keep / change / try

- **Keep:** services that can't run on the laptop run in CI, on a throwaway branch if need be.
- **Keep:** the decision rule before the number (E6, E8).
- **Change:** nothing more gets built before the keys exist. The next useful line of code depends on what
  the first live run breaks.
