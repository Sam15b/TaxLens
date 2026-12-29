# Limitations, failure modes and future work

What TaxLens does not do, where it can be wrong, and what would come next. Read this before trusting
an answer.

## Not proven yet

The code is complete and tested, but these have **never run against the real services**, because the
API keys and the Azure subscription are added last
([#29](https://github.com/Sam15b/TaxLens/issues/29)):

- **Answer quality is unmeasured.** Citation precision, answer correctness and refusal accuracy need
  a real LLM. Only retrieval has been scored, offline, on the 41-question CI subset.
- **Nothing is deployed.** `infra/deploy.sh` is tested against a fake `az`; CI's `eval`, `deploy` and
  `smoke` jobs are skipped until their secrets exist.
- **Pinecone has not been searched live.** Its store passes unit tests with a fake client. The
  contract suite has run on real Qdrant and Oracle servers.
- **No agent has used the MCP server.** A scripted MCP client has, over stdio and HTTP.

## What it can't answer

| Limit | Detail |
|---|---|
| Corpus | 17 public documents: the Income-tax Acts of 1961 and 2025, the CGST Act, 5 CBDT circulars and 9 GST notifications. No Rules, case law, treaties, state GST Acts or later amendments. Something missing should come back as "not found", but nothing notices when a source has been superseded |
| Tax calculator | FY 2025-26 only; resident individuals below 60. No surcharge above ₹50 lakh ([#10](https://github.com/Sam15b/TaxLens/issues/10)), no capital gains or other special rates ([#11](https://github.com/Sam15b/TaxLens/issues/11)). Marginal relief at the ₹12 lakh rebate is included; marginal relief on surcharge is not |
| Old regime | Caps are applied to 80C and 80D (self) only. Any other deduction counts in full, as given |
| Scanned PDFs | No OCR. A document that is mostly images gets the status `needs_ocr` and is not indexed |
| Languages | English only. Hindi text in bilingual gazettes is dropped, and the embedding model is English |
| Conversation | Every question stands alone; earlier turns are not remembered |
| Long documents in `/review` | The first 24,000 characters (about 6,000 tokens) are read; the rest is ignored |

## Where it can be wrong

- **A valid citation is not a correct answer.** The check proves that `[S1]` exists and that every
  paragraph cites something. It does not prove that the source supports the sentence. That is what
  the LLM judge in the eval measures, offline, not per answer.
- **Retrieval misses.** On the CI subset about one question in eleven has no right source in the top
  five. The model then answers from a neighbouring section or says "not found".
- **Old and new section numbers.** The 2025 Act renumbers the 1961 Act. Both are indexed, but there is
  no mapping table: "80C" finds the old Act unless the question's subject also matches the new one.
- **PII masking misses things, names above all.** Patterns with checksums (Aadhaar, GSTIN) are
  dependable. Names are found from titles, labels and a small spaCy model.
- **Prompt injection.** The scorer caught 9 of 18 attacks it had never seen. The layers behind it
  matter more: the LLM has no tools that write or send, and a review can read only its own document.
- **A small golden set.** 100 questions, 33 of them scored for retrieval in the CI subset, so one
  question moves hit@5 by 3 points. Smaller differences are noise.

## Operational limits

- **Free tiers.** Gemini's free tier may use prompts to improve Google's products, and both LLM
  providers have daily quotas. Use a paid tier or Ollama for real client data.
- **Data location.** Pinecone Starter offers one region, AWS `us-east-1`: vectors and (masked) chunk
  text are stored in the US.
- **Cold start.** The API scales to zero. The first request after an idle period waits for a
  container to start; the models then load in about 3.5 s on 1 CPU
  ([measurements](08-deployment-cicd.md#88-cold-start-and-image-size)).
- **One replica.** Rate limits are counted in the process, so a second replica would double them.
- **MCP over HTTP** uses one shared token and no TLS of its own
  ([details](09-extensions.md#stdio-or-streamable-http)).

## Future work

In order of value:

1. Run everything on #29: seed Pinecone, record the eval baseline, deploy.
2. Run E1–E4 in full and apply what wins; until then `alpha`, chunk size and `k` are sensible guesses.
3. FY 2026-27 rules, then surcharge and capital gains in the calculator.
4. An old-to-new section mapping as a lookup tool.
5. Checking each sentence against the source it cites before returning it.
6. OCR for scanned notifications.
7. A trained injection classifier behind the same `score()`.
