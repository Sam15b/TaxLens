# Runbook: deploying TaxLens to Azure

How to take TaxLens from an empty subscription to a running API and indexer, then how to watch
it, roll it back and stop paying for it. `infra/deploy.sh` does the provisioning (docs/08 § 8.2);
this page gives the order and the commands around it. Everything here stays on free tiers:
Container Apps consumption (monthly free grant, scaled to zero), Cosmos DB free tier, Pinecone
Starter, GHCR, Log Analytics' free ingestion. Key Vault and Storage cost pennies.

> **Status:** written with the script and its tests; the first real run is still pending
> (issue #29). Record what you see the first time in [Measured](#measured).

## 0. What you need

- An Azure subscription, the Azure CLI (`az login`; `az version` ≥ 2.60 has `containerapp` built
  in), and **Git Bash** or WSL for `infra/deploy.sh`.
- Docker, and a GitHub **classic PAT with `write:packages`** for the image.
- API keys in `.env`: `GOOGLE_API_KEY`, `GROQ_API_KEY`, `PINECONE_API_KEY`, `LANGSMITH_API_KEY`.
- `infra/config.env`, copied from `infra/config.env.example`, with a `SUFFIX` you keep forever.

## 1. First deployment, in order

| # | Step | Command | Check |
|---|------|---------|-------|
| 1 | Pinecone indexes (outside Azure) | `uv run python -m scripts.init_pinecone --index taxlens-prod` and `uv run python -m scripts.init_pinecone --index taxlens-ci` | Both are listed as Ready in the Pinecone console |
| 2 | Image to GHCR | `$env:GHCR_TOKEN="<PAT>"; .\scripts\publish_image.ps1` (PowerShell) | `https://github.com/Sam15b?tab=packages` lists `taxlens` |
| 3 | Make the package public | GitHub > Packages > taxlens > Package settings > Change visibility | `.\scripts\publish_image.ps1 -CheckPublic` prints `ok` |
| 4 | Export the keys | `set -a; . ./.env; set +a` (Git Bash, from the repo root) | `echo ${#PINECONE_API_KEY}` is not 0 |
| 5 | Foundations | `infra/deploy.sh providers storage eventgrid check-eventgrid` | `the event arrived` |
| 6 | Data, secrets, identity | `infra/deploy.sh cosmos keyvault identity` | No `WARNING: not stored`; the Cosmos account takes several minutes |
| 7 | Container Apps | `infra/deploy.sh environment api indexer summary` | `summary` prints `API: https://<fqdn>/docs` |
| 8 | API answers | `infra/deploy.sh check-api` | `/health answered after N s`: note N (the cold start) |
| 9 | First admin user | see below | `POST /auth/token` on `https://<fqdn>/docs` returns a token |
| 10 | One public PDF | see below | An execution `Succeeded`; the document is `indexed` |
| 11 | The public corpus | see below | Every file indexed; the poison queue is empty |

Run `check-eventgrid` (step 5) **before** step 7: once the indexer job exists, it may take the
probe's message off the queue first and the check fails (harmlessly).

Every step looks before it creates, so `infra/deploy.sh` with no arguments runs them all and only
adds what is missing. A step that dies tells you what to run first.

### Step 9: the first admin user

From your laptop, with your `az login` (the `identity` step gave you a data role on Cosmos):

```bash
DB_BACKEND=cosmos COSMOS_ENDPOINT=<COSMOS_ENDPOINT from summary> \
  uv run python -m scripts.create_user --email you@example.com --admin
```

### Step 10: one public PDF, end to end

```bash
ST=sttaxlens<SUFFIX>   # from infra/config.env
az storage blob upload --account-name $ST -c documents --auth-mode login \
  -n public/<source-id>.pdf -f data/raw/<source-id>.pdf
# within ~30 s (the scaler's polling interval) an execution starts:
az containerapp job execution list -n caj-taxlens-indexer -g rg-taxlens -o table
```

Use a file from `data/sources.yaml` (its id is the blob name), not a test fixture: everything
under `public/` goes into the prod index. When the execution shows `Succeeded`, check the
document on the API (`GET /documents` as the admin, workspace `public`): status `indexed`.

### Step 11: the public corpus

```bash
az storage blob upload-batch -d documents --destination-path public/ -s data/raw \
  --account-name $ST --auth-mode login --pattern "*.pdf"
```

Each file is a `BlobCreated` event, a queue message and (at most 2 at a time) an execution. A
file that fails five times ends up on `ingest-poison` with its document marked `failed`:

```bash
az storage message peek --account-name $ST -q ingest-poison --auth-mode login --num-messages 32
```

## 2. Reading logs

The API, live (the app must be running: call `/health` first if it scaled to zero):

```bash
az containerapp logs show -n ca-taxlens-api -g rg-taxlens --follow --tail 50
az containerapp logs show -n ca-taxlens-api -g rg-taxlens --type system   # pulls, probes, secrets
```

The indexer job: list its executions, then stream one while it runs:

```bash
az containerapp job execution list -n caj-taxlens-indexer -g rg-taxlens -o table
az containerapp job logs show -n caj-taxlens-indexer -g rg-taxlens --execution <name> --container caj-taxlens-indexer
```

Finished replicas are gone, so older logs come from Log Analytics (only with the default
`CONTAINERAPPS_LOGS=log-analytics`). In the portal: the environment > Logs, or:

```kusto
ContainerAppConsoleLogs_CL
| where ContainerJobName_s == "caj-taxlens-indexer" or ContainerAppName_s == "ca-taxlens-api"
| project TimeGenerated, ContainerAppName_s, ContainerJobName_s, Log_s
| order by TimeGenerated desc
| take 200
```

What the common failures look like:

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| System log: image pull `denied` / `unauthorized` | The GHCR package is still private | Step 3 |
| Revision `Failed`, a Key Vault reference error | The identity's Key Vault role was still propagating, or a secret is missing | `infra/deploy.sh keyvault`, then `az containerapp update -n ca-taxlens-api -g rg-taxlens --revision-suffix retry1` |
| API log: `JWT_SECRET must be set` | `jwt-secret` isn't referenced | Recreate the app: `az containerapp delete -n ca-taxlens-api -g rg-taxlens`, then `infra/deploy.sh api` |
| Cosmos `403 Forbidden` (RBAC) | Data roles still propagating (up to ~15 min), or a wrong `AZURE_CLIENT_ID` | Wait; compare `AZURE_CLIENT_ID` with `summary` |
| Executions never start | No message on `ingest-jobs` (Event Grid only routes `public/`), or a scaler auth error in the system log | `infra/deploy.sh check-eventgrid` (delete the job first), `az containerapp job show ... --query properties.configuration.eventTriggerConfig` |
| Execution `Failed` after 3600 s | A document too big for the replica timeout | Raise `--replica-timeout` with `az containerapp job update` |

## 3. Deploying a new image, and rolling back

The API runs in single-revision mode: each image change makes a new revision, and traffic moves
to it once it is healthy. The job has no revisions, only its current image.

```bash
# deploy: publish a new tag, then
.\scripts\publish_image.ps1 -Tag manual-2               # PowerShell
sed -i 's/^IMAGE=.*/IMAGE=ghcr.io\/sam15b\/taxlens:manual-2/' infra/config.env
infra/deploy.sh api indexer                              # updates the image of both, nothing else

# roll back: the same, with the previous tag
az containerapp revision list -n ca-taxlens-api -g rg-taxlens -o table   # which image ran before
sed -i 's/^IMAGE=.*/IMAGE=ghcr.io\/sam15b\/taxlens:manual-1/' infra/config.env
infra/deploy.sh api indexer
```

Tags are never reused, so a rollback always gets exactly the old bits. Changing anything else on
an existing app (env vars, scale) is not done by the script: use `az containerapp update`
(`--set-env-vars`, `--min-replicas`, ...), then record it in `infra/deploy.sh` so a fresh
deployment gets it too.

## 4. Stopping costs

Idle, the app and the job are at zero replicas and use none of the free grant. For a demo, keep
one replica warm (no cold start) and put it back afterwards:

```bash
az containerapp update -n ca-taxlens-api -g rg-taxlens --min-replicas 1   # before the demo
az containerapp update -n ca-taxlens-api -g rg-taxlens --min-replicas 0   # after
```

To stop everything, delete the resource group. It removes every Azure resource above:

```bash
az group delete -n rg-taxlens --yes --no-wait
```

- The Key Vault stays soft-deleted for 7 days, keeping its name; `infra/deploy.sh keyvault`
  recovers it if you redeploy within that time (`az keyvault purge -n kv-taxlens-<SUFFIX>` frees
  it at once).
- Deleting the Cosmos account frees the subscription's one free-tier account for the next deploy.
- Pinecone and GHCR are outside Azure: delete the `taxlens-prod` index in the Pinecone console if
  you want it gone too.
- Set a budget alert on the resource group (docs/08 § 8.1) the first time you deploy.

## Measured

Filled in from the first real run (issue #29).

| What | Value |
|------|-------|
| `check-api` cold start (first `/health` after scale-to-zero) | _not measured yet_ |
| Indexer execution for one Act PDF (start to `Succeeded`) | _not measured yet_ |
| Image size on GHCR | _not measured yet_ (CI's docker-image job prints the local size) |
