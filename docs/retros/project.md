# Project retro: TaxLens in 30 days

**2026-11-02 → 2026-12-27.** 30 planned days in five sprints, over eight calendar weeks.

## Where it ended

A complete, tested system that has not met its real services yet. Ingestion, cited answers, document
review, a tax calculator, PII masking, tenant isolation, three vector backends, an eval gate, scripted
Azure deployment and an MCP server all exist. No LLM has answered a golden question, and nothing runs in
Azure ([limitations](../limitations.md)).

| | |
|---|---|
| Retrieval, CI subset, offline | hit@5 0.909 (30 of 33) |
| Answer correctness, citation precision | not measured |
| Tests run by default | 1,316 |
| Code | about 9,000 lines in `taxlens/`, 14,000 in `tests/` |
| Cost | ₹0: free tiers, public-repository CI, and no cloud resource created |

## Velocity

| Sprint | Commits | Tests at the end |
|---|---:|---:|
| 1 Ingestion, first answers | 43 | 235 |
| 2 Routing, calculator, evaluation | 32 | 392 |
| 3 Privacy, security, async indexing | 36 | 879 |
| 4 Azure and CI/CD | 42 | 1,116 |
| 5 Extensions, release | 40 | 1,316 |

(Without merges, as counted in each sprint's retro.) The pace was even. The plan assumed five to six
weeks; the difference is one gap of two and a half weeks in November.

## What worked

- **Interfaces with contract tests.** `VectorStore` and `Repository` were written before their second
  implementation. Oracle and Cosmos DB then came down to passing a suite that already existed.
- **Checking the data by hand.** Real gazette PDFs broke assumptions that no fixture had: glyph codes for
  text, headings in the margin.
- **Trying to break it.** One day with failing providers and real memory limits found four bugs that over
  a thousand green tests had missed.
- **Writing "pending" instead of a number.** It kept the docs honest and gave one list (#29) of what is
  unproven.

## What we would do differently

- **Create the keys and accounts on day 1.** This is the one that matters. They were left for the end, so
  every demo since Sprint 1 ran on fakes and the largest risk is still ahead. The free tiers should have
  covered it.
- **Measure before tuning.** `alpha`, chunk size and `k` are still first guesses, because the first E1 run
  ran out of memory on a laptop and never moved to CI. E8 showed that it takes about ten minutes there.
- **Fewer extensions, one deployment.** A second and third vector database say less than a live URL.
- **Run the image under production limits as soon as it exists.**

## Open issues

| Issue | State |
|---|---|
| #29 Live runs with keys and Azure | Next. #23, #27, #46, #47, #48 and #49 are open only for their live parts |
| #43 Dependabot Python updates | Fixed; its update PRs open again, so it can be closed after a look |
| #10 Surcharge, #11 special-rate income | Future |
