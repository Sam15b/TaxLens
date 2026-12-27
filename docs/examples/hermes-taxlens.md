# Using TaxLens from a Hermes agent

[Hermes Agent](https://github.com/NousResearch/hermes-agent) (Nous Research) is an MCP client, so it
can use the four TaxLens tools. This page has the config, a task that needs three of them in order,
and what to look for in the result.

> **Status: the Hermes run is pending ([#29](https://github.com/Sam15b/TaxLens/issues/29)).** It
> needs Hermes with a model, and the Gemini/Groq and Pinecone keys behind `ask_tax_question`. The
> config below follows the Hermes docs (read 2026-12-27) but has not been run. What has been run is
> the same three calls over the same HTTP endpoint from a scripted MCP client:
> [below](#checked-so-far). The transcript goes here once it exists.

## 1. Start TaxLens and its MCP server

Create the service user and its token first ([docs/09 § 9.3](../09-extensions.md#set-it-up), steps 1
and 2). Then pick one:

**Hermes on the same machine: stdio.** Nothing to start; Hermes runs the server itself.

**Hermes elsewhere, or in a container: HTTP.** Generate a second token for the MCP endpoint and put
both in `.env`:

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"   # -> MCP_AUTH_TOKEN
docker compose --profile mcp up -d        # http://localhost:8090/mcp
```

## 2. Tell Hermes about it

In `~/.hermes/config.yaml` (`hermes config path` prints the real location):

```yaml
mcp_servers:
  taxlens:
    # HTTP
    url: "http://localhost:8090/mcp"
    headers:
      Authorization: "Bearer ${TAXLENS_MCP_TOKEN}"   # in ~/.hermes/.env: the MCP_AUTH_TOKEN value
    timeout: 200          # one /ask can take up to 180 s before TaxLens itself gives up
```

or, for stdio:

```yaml
mcp_servers:
  taxlens:
    command: "uv"
    args: ["--directory", "E:/TaxLens", "run", "python", "-m", "taxlens.mcp_server.server"]
    env:
      TAXLENS_API_URL: "http://localhost:8000"
      TAXLENS_SERVICE_TOKEN: "${TAXLENS_SERVICE_TOKEN}"
      TAXLENS_WORKSPACE_ID: "${TAXLENS_WORKSPACE_ID}"
    timeout: 200
```

Check it with `hermes mcp test taxlens`: it should list four tools.

## 3. The task

```powershell
hermes chat --oneshot -q "Client note: Ravi Sharma, PAN ABCPK1234F, phone 9876543210, salary Rs 14,00,000 for FY 2025-26, pays LIC premium of Rs 90,000. First mask the personal data. Then find out which section covers the LIC premium and whether it helps under the new regime. Then compute the tax under the new regime. Answer in five lines with the citations, and never repeat the name, PAN or phone number."
```

(The person is made up.) The right sequence:

| # | Tool | Why | Right arguments |
|---|---|---|---|
| 1 | `redact_pii` | the note holds a name, a PAN and a phone number | the whole note, `placeholder` |
| 2 | `ask_tax_question` | a question about the law | self-contained, with no personal data |
| 3 | `compute_income_tax` | a figure from a known income | `gross_income=1400000`, `regime="new"` |

What usually goes wrong, and so what to read the transcript for: masking *after* the question was
asked, a question that needs the note to make sense ("does it help them?"), `14` instead of
`1400000`, the figure taken from `ask_tax_question`, or the `basis` and disclaimer dropped.

Export the session with `hermes sessions export out.md --format md --redact`.

Hermes and its model see the note before `redact_pii` does. Masking protects what is passed on, not
what was typed: use a local model if the note itself must not leave the machine.

## Checked so far

2026-12-27, a scripted client on the official `mcp` SDK → the MCP server over streamable HTTP → the
real API, all on one laptop, with no LLM or Pinecone key. The order is hard-coded: this shows that
the transport, the tokens and the tools work, not that an agent picks them well.

| Call | Result |
|---|---|
| no token / wrong token | `401 {"error":"invalid_token"}` |
| list tools | the four tools |
| `redact_pii` on the note | `<PERSON_1>, PAN <IN_PAN_1>, phone <PHONE_NUMBER_1>, salary Rs 14,00,000...` |
| `ask_tax_question` | `llm_unavailable (HTTP 503): no LLM provider available (gemini: GOOGLE_API_KEY is not set; ...)`: the expected one-line tool error |
| `compute_income_tax`, 1400000 | `total_tax` 81,900 with the slab breakdown |

## Tool descriptions

Tightening the descriptions from what the agent gets wrong is the other half of this exercise, so it
waits for the run too: guessing the fixes beforehand would prove nothing.
