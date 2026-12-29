# E6 — Gemini vs Groq gpt-oss vs Ollama-Llama

Three answer models on the same questions, the same retrieved chunks and the same judge.

> **Status: harness built, results pending.** The run needs `GOOGLE_API_KEY` and `GROQ_API_KEY`
> (the keys are added at the end of the project, issue #29) and a running Ollama, which needs
> Docker on the dev machine. The table below is printed from `eval/benchmarks/llms.json` by
> `--render` once that file exists. Nothing here is estimated.

## The candidates

| Candidate | Role in TaxLens today | Where it runs | What leaves the machine |
|---|---|---|---|
| `gemini:gemini-3.5-flash-lite` | answer model (`LLM_MODEL`) | Gemini API, free tier | the masked question and the retrieved chunks |
| `groq:openai/gpt-oss-120b` | fallback (`LLM_FALLBACK_MODEL`) | Groq, free tier | the same |
| `ollama:llama3.1:8b` | none yet | your machine (`docker compose --profile local-llm`) | nothing |

## How it's run

```powershell
docker compose --profile local-llm up -d ollama
docker compose exec ollama ollama pull llama3.1:8b
uv run python -m eval.compare_llms                 # the three candidates, CI subset (41 questions)
uv run python -m eval.compare_llms --local         # retrieval without Pinecone (see below)
uv run python -m eval.compare_llms --render eval/benchmarks/llms.json
```

`eval/compare_llms.py` runs each candidate through the whole answer graph (router, retrieval,
generation with the citation check and retry, calculator) and scores it with the same evaluators
as the CI gate. What it holds equal:

- **Retrieval.** Every search goes through one cache that is filled before the first candidate
  runs, so all three get exactly the same chunks, and no model's latency includes a search. The
  report's `misses_after_prefetch` counts searches the prefetch didn't cover; 0 means the chunks
  were identical for every model. The store is the configured `VECTOR_BACKEND`, or with `--local`
  Qdrant's in-process mode on the CI corpus (the cached BGE vectors, no Pinecone key).
- **No fallback.** `LLM_FALLBACK_PROVIDER` is switched off for the run. Otherwise a rate-limited
  Gemini call would be answered by Groq and counted as Gemini's.
- **One judge for all.** `groq:qwen/qwen3.8-27b` scores answer correctness for every
  candidate. It is not a Gemini, gpt-oss or Llama model: judges tend to prefer answers from their
  own family, and the app's usual judge, Groq's gpt-oss 120B, is one of the candidates. The
  runner refuses a candidate as its own judge. Check that the model is still on Groq's list before
  a run, or pass another with `--judge`.
- **The same settings.** Temperature 0 for every provider, `k = 8`, the same prompts
  (`PROMPT_VERSION`), one question at a time.

Recorded per candidate: answer correctness (judge), citation validity, citation precision,
must-include rate, refusal accuracy, calculator exact match, latency p50/p95 per question and
tokens per question. A candidate that can't run (no key, Ollama down or the model not pulled) is
recorded as skipped with the reason.

## Results

Pending. The CI subset, 41 questions: act sections, old → new Act mappings, GST notifications,
calculations, multi-hop and out-of-scope questions.

| Model | answer correctness | citation validity | citation precision | must-include | refusal accuracy | calc exact | p50 s | p95 s | tokens / question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemini:gemini-3.5-flash-lite | pending | | | | | | | | |
| groq:openai/gpt-oss-120b | pending | | | | | | | | |
| ollama:llama3.1:8b | pending | | | | | | | | |

## Recommendation

**Provisional: the rules are fixed now, the choice follows from the run.**

- **Default model:** the candidate with the highest answer correctness among those that clear the
  gate's citation validity floor (0.98). Two candidates within 0.03 of each other, the gate's
  tolerance, count as a tie, and the tie goes to the lower p95 latency. Until the run, Gemini 3.5
  Flash-Lite stays the default.
- **Fallback:** the best cloud model from a *different provider* than the default. The fallback
  exists for 429s and outages, which hit a whole provider at once, so a second model from the same
  provider doesn't help. Until the run, Groq's gpt-oss 120B stays the fallback.
- **Local, for privacy:** Ollama whenever a document must not leave the machine. Free tiers of the
  cloud providers may retain prompts (docs/07-security-compliance.md), and masking
  removes identifiers but not the substance of a client's affairs. The run shows what that costs:
  whether the 8B model clears the gate's floors, and how much slower it is on the dev machine's CPU.
  Set `LLM_PROVIDER=ollama` and `LLM_FALLBACK_PROVIDER=` (empty) so nothing falls back to the cloud.

## Caveats

- Rate-limited calls are retried with backoff, and the waiting counts as latency. One question
  at a time keeps that rare, but a free-tier run can still show it: compare p50s first.
- Ollama's latency depends on the hardware (CPU or GPU, memory), so it only compares with the
  cloud models on the machine it was measured on. The report records the host.
- The router is an LLM call too, so a candidate that misroutes a question (to calc, or to a
  refusal) loses that question. That is part of what's measured.
- 41 questions are enough to separate a strong model from a weak one, not two close ones: a
  difference of one or two answers is noise.
