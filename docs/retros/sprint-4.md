# Sprint 4 review and retro: Azure, CI/CD with the eval gate

**Dates:** 2026-12-06 → 2026-12-14 · **Goal:** a merge to `main` deploys itself to free-tier Azure,
and a change that makes the answers worse can't get there.

## What shipped

| Day | Area | Delivered |
|----:|------|-----------|
| 19 | Foundations | `infra/deploy.sh`: storage + queues, Event Grid, Cosmos DB free tier, Key Vault, a managed identity with data-plane roles, an append-only role on the audit log. Safe to re-run |
| 20 | Compute | The API as a scale-to-zero Container App, the indexer as a queue-triggered job, no keys in either, the image on public GHCR, the runbook |
| 21 | CI/CD | Build on every PR; push, deploy over OIDC and smoke-test on `main`; a `/ready` that checks every dependency; gitleaks |
| 22 | Eval gate | 41 questions per PR in throwaway Pinecone namespaces, one edited PR comment, a nightly LangSmith run, the baseline only through a PR |
| 23 | Hardening | Rate limits, upload checks, `pip-audit` + Dependabot, the gate proven offline |
| 24 | Stabilising | Four bugs found by using the app, a smaller image, warm-up at startup |

## What is not done

**Nothing runs in Azure yet, and no live eval has run.** Everything above is written, tested and
merged, but the subscription, the GitHub OIDC setup and the API keys don't exist yet. The keys are
planned for the end of the project. Until then CI skips `eval`, and with it `deploy` and `smoke`:
GitHub skips a job when one it depends on, directly or not, was skipped. So an image the gate never
saw is never deployed. The open steps are on #29.

## Demo

Planned: the live URL, one `/ask`, one upload → index → review, the Actions history and the PR the
eval gate blocked.

> **Pending** on #29: the recording, the live URL and the red-gate PR. The offline evidence for the
> gate is in the [README](../../README.md#quality-gate): hit@5 0.909 passes, 0.576 fails.

Day 24's "use the deployed app for 30 minutes" was therefore done against the real API on a laptop:
real uvicorn, SQLite, Azurite and provider SDKs, with a local server in place of Gemini and Groq
that could answer 429 or 500, and an in-memory index that showed new chunks 20 s late, as Pinecone
may.

## Found by using it (day 24)

| Issue | What a user would have seen | Fix |
|---|---|---|
| #40 | Gemini and Groq both over quota: a plain-text 500 | 503 with `Retry-After` and the request id; the same for Pinecone |
| #41 | Any sizeable PDF: the indexer is killed for memory (16 chunks were enough). The 1961 Act: indexed twice at once, then marked failed | Batches that fit in 2 GiB, messages renewed while the work runs, a 4-hour limit |
| #42 | `/review` straight after `indexed`: "no findings", with a 200 | `indexed` now means searchable; an incomplete document is a 409 |
| #43 | Every Dependabot Python update failed | The spaCy model's metadata is declared instead of downloaded; to be confirmed by the next run |

Each has a regression test; the memory limit is checked in CI on the real image.

## Numbers

| What | Value |
|---|---|
| Image to pull | 1,245 → 917 MB |
| First `/ask` after a wake-up (laptop, fake LLM) | 7.1 → 3.6 s |
| Container start → models loaded (1 CPU, 2 GiB) | 3.3 → 3.5 s: no gain, imports and loads were already that short |
| Indexer peak memory | over 2 GiB (killed) → 1.58 GB |
| CI on a PR, without the eval | 3 to 6 minutes |
| Tests run by default | 1,116 passing (879 at the end of Sprint 3) |
| Cost so far | ₹0: no Azure resource exists. GHCR, GitHub Actions on a public repository and Dependabot are free |

Method and details: [docs/08 § 8.8](../08-deployment-cicd.md#88-cold-start-and-image-size).

## What surprised us

- **Fakes hide resource limits.** Over a thousand green tests, and the indexer could not have
  embedded a single Act in its replica. Nothing had ever run the models inside 2 GiB.
- **A library counts the host's cores, not the container's.** One ONNX thread on one CPU is
  2–3 times faster than the default.
- **The optimisation that looked obvious didn't show.** Loading models at startup doesn't make
  `/ready` faster, because the first probe already loaded them. It helps the person who signs in and
  then asks, which is why that got measured too.
- **uv's cache doubled the image.** 630 MB of the 1,245 MB pull was one layer holding every package
  twice.

## Keep / change / try

- **Keep:** the fake `az` and the workflow tests that pin invariants, while there is no subscription.
- **Keep:** measuring before writing the claim down.
- **Change:** run the image under its real limits from the day it exists, not six days later.
- **Change:** the live setup is now the biggest risk. Four sprints of live checks wait behind it, and
  the first real run will find problems that no fake did.
- **Try:** using the app with broken dependencies once per sprint; an hour found four bugs.

## Velocity

- 6 sprint days, 42 commits (34 in days 19–23). Every planned commit landed except day 23's live
  demo PR; days 19–22's code is complete and its live runs are not.

## Sprint 5

| Day | Issue |
|----:|-------|
| 25 | #44 Qdrant backend |
| 26 | #45 Oracle AI Vector Search backend |
| 27 | #46 Backend benchmark + LLM comparison (needs the keys) |
| 28 | #47 MCP server |
| 29 | #48 Hermes integration + reranker |
| 30 | #49 README, diagrams, demo video, v1.0.0 |
| — | #29 Live runs with keys and Azure; #10, #11 calculator stretch |
