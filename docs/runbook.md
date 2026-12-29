# Runbook: deploying TaxLens to Azure

How to take TaxLens from an empty subscription to a running API and indexer, then how to watch
it, roll it back, keep the CI eval gate tidy and stop paying for it. `infra/deploy.sh` does the provisioning (docs/08 § 8.2);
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

Each file is a `BlobCreated` event, a queue message and (at most 2 at a time) an execution. On
one CPU a chunk takes 2–3 s, so the Income-tax Act, 1961 (2,035 chunks) runs for over an hour; the
worker renews its queue message meanwhile. A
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
| Execution `Failed` with exit code 137 | Out of memory: the replica has 2 GiB | Check `SPARSE_BATCH` and `BATCH_SIZE` in `taxlens/llm/embeddings.py` (1 and 8); memory grows with them |
| Executions never start | No message on `ingest-jobs` (Event Grid only routes `public/`), or a scaler auth error in the system log | `infra/deploy.sh check-eventgrid` (delete the job first), `az containerapp job show ... --query properties.configuration.eventTriggerConfig` |
| Execution `Failed` after 14400 s | A document too big for the replica timeout | Raise `--replica-timeout` with `az containerapp job update` |

## 3. Deploying a new image, and rolling back

Every merge to `main` deploys itself: the `ci` workflow builds the image, pushes
`ghcr.io/sam15b/taxlens:sha-<full commit sha>` (and `latest`), sets it on the API app and the
indexer job, checks that the new revision is active and runs that tag, then smoke-tests it
(`/ready` through the cold start, `/health`, one `/ask`). The jobs are `build → deploy → smoke`
in the run's graph; a red `smoke` means the new revision is live but broken: roll back (below).

The API runs in single-revision mode: each image change makes a new revision, and traffic moves
to it once it is healthy. The job has no revisions, only its current image.

### 3.1 One-time setup for CI deploys

Run once, after the first deployment (§ 1) works. Steps a and b are in docs/08 § 8.3.

| # | Step | Check |
|---|------|-------|
| a | Entra app `gh-taxlens-deploy` + service principal, **Contributor** on `rg-taxlens` only | `az role assignment list --assignee <appId> -o table` shows one row |
| b | Federated credential, subject `repo:Sam15b/TaxLens:environment:production` | `az ad app federated-credential list --id <appId>` |
| c | GitHub > Settings > Environments > New environment `production` (optional: yourself as required reviewer, and *Deployment branches: main*) | It is listed |
| d | Secrets on the `production` environment: `AZURE_CLIENT_ID` (the app id), `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `SMOKE_TOKEN` (§ 3.2). None of them opens Azure on its own: OIDC needs this repository's run | `gh secret list --env production` |
| e | GHCR lets this repository's workflows push: Packages > taxlens > Package settings > *Manage Actions access* > add `Sam15b/TaxLens` with role **Write** (the package was first pushed by hand, so it isn't linked yet). Keep visibility **Public** | The next `build` on `main` pushes; a private package fails its *pulled anonymously* step |
| f | Repository variable `DEPLOY_ENABLED=true`: without it `deploy` and `smoke` are skipped. Optional: `AZURE_RESOURCE_GROUP`, `API_APP`, `INDEXER_JOB` if you changed the names in `infra/config.env` (defaults: `rg-taxlens`, `ca-taxlens-api`, `caj-taxlens-indexer`) | — |
| g | Repository secrets (Settings > Secrets and variables > Actions > *Repository*): `PINECONE_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` for the `eval` job and the baseline workflow, `LANGSMITH_API_KEY` for the nightly run. The deployed apps read theirs from Key Vault, not from these | `gh secret list` shows four; on the next PR the `eval` job runs instead of being skipped (until then `eval-keys` passes with a notice naming the missing keys) |
| h | Settings > Actions > General > *Allow GitHub Actions to create and approve pull requests* (the baseline workflow opens a PR) | § 5.2 opens its PR |
| i | After g and a first green `eval`: set the repository variable `EVAL_REQUIRED=true` (a missing key then fails CI instead of skipping the gate), and protect `main`: require a PR and the `lint-test`, `gitleaks` and `eval` checks. A skipped job counts as passed, so don't require `eval` without the variable | A direct push to `main` is refused; a PR with a red `eval` can't be merged (low scores turn it red only with `enforce = true`, § 5.3) |

### 3.2 The smoke-test account and `SMOKE_TOKEN`

A service account whose token can only `ask`; it belongs to no workspace, so it only sees the
public corpus. The token is signed with the deployment's `jwt-secret`, so it must be issued
against the cloud repository with that secret (Git Bash, your `az login`):

```bash
source infra/config.env
export DB_BACKEND=cosmos COSMOS_DATABASE=taxlens
export COSMOS_ENDPOINT=$(az cosmosdb show -n cosmos-taxlens-$SUFFIX -g rg-taxlens --query documentEndpoint -o tsv)
export JWT_SECRET=$(az keyvault secret show --vault-name kv-taxlens-$SUFFIX -n jwt-secret --query value -o tsv)

# a random password nobody needs: the account only ever uses the token
python -c "import secrets; print(secrets.token_urlsafe(32))" \
  | uv run python -m scripts.create_user --email smoke@taxlens.invalid --service --password-stdin
uv run python -m scripts.issue_token --email smoke@taxlens.invalid --scope ask --days 180 \
  | gh secret set SMOKE_TOKEN --env production
unset JWT_SECRET
```

The token never appears on screen. Every request re-checks the account, so deactivating it
revokes the token at once. Rotate it (same two last commands) before the 180 days run out, and
after `jwt-secret` changes. Each smoke `/ask` writes one audit row under `public`.

### 3.3 Rolling back

Tags are never reused, so a rollback always gets exactly the old bits. Find the previous good
tag, then point both at it:

```bash
az containerapp revision list -n ca-taxlens-api -g rg-taxlens \
  --query "[].{name:name, image:properties.template.containers[0].image, active:properties.active}" -o table
IMAGE=ghcr.io/sam15b/taxlens:sha-<previous sha>
az containerapp update     -n ca-taxlens-api      -g rg-taxlens --image "$IMAGE"
az containerapp job update -n caj-taxlens-indexer -g rg-taxlens --image "$IMAGE"
```

Then revert the bad commit on `main` with a PR: the next merge deploys `main` again, so a manual
rollback lasts only until then. Re-running a workflow deploys the image that run pushed (a tag
already in GHCR is not rebuilt).

### 3.4 Deploying by hand

Still possible, e.g. before CI is set up: publish a `manual-N` tag and let the script set it.

```bash
.\scripts\publish_image.ps1 -Tag manual-2               # PowerShell
sed -i 's/^IMAGE=.*/IMAGE=ghcr.io\/sam15b\/taxlens:manual-2/' infra/config.env
infra/deploy.sh api indexer                              # updates the image of both, nothing else
```

Changing anything else on an existing app (env vars, scale) is not done by the script or CI: use
`az containerapp update` (`--set-env-vars`, `--min-replicas`, ...), then record it in
`infra/deploy.sh` so a fresh deployment gets it too.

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

## 5. The eval gate

Every PR from this repository runs the CI subset (41 questions) against the `taxlens-ci` index
and comments the metrics table (docs/08 § 8.4). The job's namespaces (`ci-<run>-<attempt>-`) are
deleted at its end, even when it fails or is cancelled.

### 5.1 Leftover namespaces

A runner that dies mid-job never reaches the cleanup step. The Starter plan allows 100
namespaces per index, so look now and then (needs `PINECONE_API_KEY` in `.env`):

```bash
uv run python -m scripts.cleanup_pinecone --index taxlens-ci --prefix ci- --dry-run
uv run python -m scripts.cleanup_pinecone --index taxlens-ci --prefix ci-<run_id>-   # one dead run
uv run python -m scripts.cleanup_pinecone --index taxlens-dev --prefix test- --dry-run
```

Don't delete `ci-`, `nightly-` or `baseline-` as a whole while a run is in progress
(Actions tab): it would empty that run's index under it. The script refuses prefixes that could
match the real `public` or `ws-...` namespaces.

### 5.2 Updating the baseline

When `main` gets better (or a change makes a metric worse on purpose), run *Actions →
update-baseline → Run workflow* on `main`. It opens `chore(eval): update baseline` with the new
numbers next to the old ones. Review the table, then merge it like any PR. Without a
`BASELINE_PR_TOKEN` secret, CI doesn't start on that PR: close and reopen it.

### 5.3 When the gate fails

The scores are report only while `eval/thresholds.toml` has `enforce = false`: the first two cases
below show as warnings and `eval` stays green. With `enforce = true` they fail the job.

- **A metric under its floor or down from the baseline**: the PR comment names it. The
  `eval-results` artifact has every question's answer, top hits and scores.
- **`N/41 questions errored`**: usually a free-tier limit (429s after the retries). Re-run the
  job the next day, or shrink `ci:` in `eval/subsets.yaml` (docs/08 § 8.4, free-tier cost).
- **Before scoring** (download, seed): the comment says "did not finish"; the job log has the
  step.
- **`eval-keys` failed**: `EVAL_REQUIRED=true` and a secret is missing or was deleted; its log
  names it. (Without the variable, the same situation skips `eval` with a notice.)

### 5.4 Proving the gate (once, when the keys exist)

The evidence for the README is a real PR that the gate blocked. Do this after the secrets are set,
`eval` has passed on a PR, `eval/baseline.json` is merged (§ 5.2) and `eval/thresholds.toml` has
`enforce = true`:

```bash
git switch main && git pull && git switch -c demo/eval-gate-k1
sed -i 's/retrieval_k: int = 8/retrieval_k: int = 1/' taxlens/config.py
git commit -am "exp(retrieval): set retrieval_k to 1 to demonstrate eval gate"
git push -u origin HEAD
gh pr create --base main --title "demo: eval gate blocks a retrieval regression" \
  --body "Deliberately worse: one retrieved chunk instead of eight. Not for merging."
```

1. Wait for `eval` to go red and the comment to show which metrics fell. If it stays green, the
   demo has found a hole in the thresholds: fix that first.
2. Save a screenshot of the check and the comment as `docs/img/eval-gate-fail.png`.
3. `gh pr close <number>`, without merging and without deleting the PR or its comment.
4. In the README's *Quality gate* section, replace the "live demo" note with the link and the
   screenshot.

## Measured

Filled in from the first real run (issue #29).

| What | Value |
|------|-------|
| CI `eval` job: seed (1,600 chunks) + 41 questions, end to end | _not measured yet_ |
| Pinecone write units used by one `eval` run (Pinecone console, usage) | _not measured yet_ (estimate 7–8 k, docs/08 § 8.4) |
| `check-api` cold start (first `/health` after scale-to-zero) | _not measured yet_ |
| CI `deploy` job (both `az ... update` calls to an active revision) | _not measured yet_ |
| CI `smoke` job: first `/ready` (cold start + model load) | _not measured yet_ |
| Indexer execution for one Act PDF (start to `Succeeded`) | _not measured yet_ |
| Image size on GHCR (compressed) | 1,245 MB on 2026-12-13; 917 MB for the day-24 image (measured in CI, docs/08 § 8.8) |
