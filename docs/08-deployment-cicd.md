# 8. Deployment and CI/CD

## 8.1 Azure resources

| Resource | Name (example) | Purpose | Cost tip |
|----------|----------------|---------|----------|
| Resource group | `rg-taxlens` | Everything in one place, so cleanup is a single delete | — |
| Storage account | `sttaxlens<suffix>` | Blob container `documents`, queues `ingest-jobs`, `ingest-poison` | Standard_LRS, costs very little |
| Event Grid system topic + subscription | `blob-created-to-queue` | `BlobCreated` on `documents/public/` → `ingest-jobs` | Free tier covers this volume |
| Azure Cosmos DB for NoSQL | `cosmos-taxlens-<suffix>` | App data: users, workspaces, memberships, documents, audit log | Free tier (1000 RU/s + 25 GB, one account per subscription) |
| Pinecone (SaaS, not Azure) | indexes `taxlens-ci`, `taxlens-prod` | Vectors + masked chunk text | Starter plan is free; one project, separate indexes per environment |
| Key Vault | `kv-taxlens-<suffix>` | API keys (Gemini, Groq, Pinecone, LangSmith), JWT secret | Pennies |
| User-assigned managed identity | `id-taxlens` | Key Vault, Storage and Cosmos data-plane access, no keys | Free |
| Container Apps environment | `cae-taxlens` | Hosts the app + job, Log Analytics | Consumption plan has a monthly free grant |
| Container App | `ca-taxlens-api` | FastAPI | `min-replicas 0` (cold start) or 1 for demos |
| Container Apps Job | `caj-taxlens-indexer` | Queue-triggered indexer | Only bills while running |
| Container App (optional) | `ca-taxlens-phoenix` | Hosted Phoenix | Or keep Phoenix local and use Phoenix Cloud |
| Image registry | GitHub Container Registry (`ghcr.io`) | Docker images | Free; Azure Container Registry Basic is the alternative |

**Set a budget alert** on the resource group, e.g. ₹1,000/month with alerts at 50/80/100%.
Delete the resource group when you are not demoing.

Region: `centralindia` is the natural choice for Indian tax data. Check that every service above
is available there and fall back to `southindia` if one isn't.

## 8.2 Provisioning script (`infra/deploy.sh`)

Run it in Git Bash or WSL. Once it works, port it to Bicep (`infra/main.bicep`).

The listing below is the outline. The script in the repo runs it as named steps
(`providers storage eventgrid cosmos keyvault identity environment api indexer summary`, plus
the opt-in checks `check-eventgrid` and `check-api`), takes its names from `infra/config.env`
(template: `infra/config.env.example`) and looks before every create, so running it again only
adds what is missing. It also stores a secret only when the value changed, never regenerates
`jwt-secret`, recovers a soft-deleted vault, refuses a container whose partition key differs,
refuses to create a Container App whose Key Vault secrets are missing, and, for an existing app
or job, changes only the image (when `IMAGE` changed). `tests/unit/test_deploy_script.py` runs it
against a fake `az`. The order of a first deployment, logs, rollback and clean-up are in the
[runbook](runbook.md).

Where the script differs from this outline: the API has `--max-replicas 1` (one replica stays in
the free grant); the job has `--max-executions 2`, `--replica-retry-limit 0` (the queue retries,
up to the poison queue) and `--mi-user-assigned`; the job gets only the secrets it uses
(`jwt-secret`, `pinecone-api-key`, and `storage-conn` for the scaler), and neither app gets
`storage-conn` as a variable; `PHOENIX_COLLECTOR_ENDPOINT` is empty; and the job's command is
`taxlens-indexer`, a launcher in the image for `python -m taxlens.worker.indexer --once`, because
`--args` can't take values that start with `-`.

```bash
#!/usr/bin/env bash
set -euo pipefail

SUFFIX=${SUFFIX:-$(openssl rand -hex 3)}
LOC=centralindia
RG=rg-taxlens
ST=sttaxlens$SUFFIX
COSMOS=cosmos-taxlens-$SUFFIX
KV=kv-taxlens-$SUFFIX
ENV=cae-taxlens
ID=id-taxlens
IMAGE=ghcr.io/<your-github-user-lowercase>/taxlens:latest

az extension add --name containerapp --upgrade -y
for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.EventGrid \
          Microsoft.DocumentDB Microsoft.KeyVault Microsoft.Storage; do
  az provider register --namespace $ns --wait
done

az group create -n $RG -l $LOC

# ── Storage: blob container + queues ────────────────────────────
az storage account create -n $ST -g $RG -l $LOC --sku Standard_LRS --kind StorageV2 \
  --allow-blob-public-access false --min-tls-version TLS1_2
ST_ID=$(az storage account show -n $ST -g $RG --query id -o tsv)
ME=$(az ad signed-in-user show --query id -o tsv)
az role assignment create --assignee $ME --role "Storage Blob Data Contributor"  --scope $ST_ID
az role assignment create --assignee $ME --role "Storage Queue Data Contributor" --scope $ST_ID
sleep 30   # RBAC propagation
az storage container create --account-name $ST -n documents     --auth-mode login
az storage queue     create --account-name $ST -n ingest-jobs   --auth-mode login
az storage queue     create --account-name $ST -n ingest-poison --auth-mode login

# ── Event Grid: public corpus uploads -> queue ─────────────────
az eventgrid event-subscription create \
  --name blob-created-to-queue \
  --source-resource-id $ST_ID \
  --endpoint-type storagequeue \
  --endpoint "$ST_ID/queueservices/default/queues/ingest-jobs" \
  --included-event-types Microsoft.Storage.BlobCreated \
  --subject-begins-with /blobServices/default/containers/documents/blobs/public/

# ── Cosmos DB for NoSQL (app data: users, workspaces, documents, audit) ──
# Free tier: one account per subscription. If yours is used up, drop --enable-free-tier
# (or use --capabilities EnableServerless and remove --throughput below).
az cosmosdb create -n $COSMOS -g $RG \
  --locations regionName=$LOC failoverPriority=0 isZoneRedundant=False \
  --default-consistency-level Session \
  --enable-free-tier true
az cosmosdb sql database create -a $COSMOS -g $RG -n taxlens --throughput 1000   # shared RU/s
# Exactly taxlens/storage/cosmos_repo.py CONTAINERS; no unique key policies (ids give uniqueness)
for spec in "users:/id" "user_emails:/id" "workspaces:/id" "memberships:/user_id" \
            "documents:/workspace_id" "audit_log:/workspace_id"; do
  az cosmosdb sql container create -a $COSMOS -g $RG -d taxlens \
    -n "${spec%%:*}" --partition-key-path "${spec#*:}"
done
COSMOS_ENDPOINT=$(az cosmosdb show -n $COSMOS -g $RG --query documentEndpoint -o tsv)

# ── Pinecone (SaaS, outside Azure) ─────────────────────────────
# Create the prod index once from your machine:
#   PINECONE_API_KEY=... PINECONE_INDEX=taxlens-prod uv run python scripts/init_pinecone.py
# The API key is stored in Key Vault below.

# ── Key Vault + secrets ─────────────────────────────────────────
az keyvault create -n $KV -g $RG -l $LOC --enable-rbac-authorization true
KV_ID=$(az keyvault show -n $KV --query id -o tsv)
az role assignment create --assignee $ME --role "Key Vault Secrets Officer" --scope $KV_ID
sleep 30
az keyvault secret set --vault-name $KV -n pinecone-api-key  --value "$PINECONE_API_KEY" > /dev/null
az keyvault secret set --vault-name $KV -n jwt-secret        --value "$(openssl rand -base64 48)" > /dev/null
az keyvault secret set --vault-name $KV -n google-api-key    --value "$GOOGLE_API_KEY"  > /dev/null
az keyvault secret set --vault-name $KV -n groq-api-key      --value "$GROQ_API_KEY"    > /dev/null
az keyvault secret set --vault-name $KV -n langsmith-api-key --value "${LANGSMITH_API_KEY:-none}" > /dev/null
# KEDA's queue scaler needs a connection string (or managed identity, see note below)
ST_CONN=$(az storage account show-connection-string -n $ST -g $RG --query connectionString -o tsv)
az keyvault secret set --vault-name $KV -n storage-conn --value "$ST_CONN" > /dev/null

# ── Managed identity + roles ────────────────────────────────────
az identity create -n $ID -g $RG -l $LOC
ID_RES=$(az identity show -n $ID -g $RG --query id -o tsv)
ID_PRINCIPAL=$(az identity show -n $ID -g $RG --query principalId -o tsv)
ID_CLIENT=$(az identity show -n $ID -g $RG --query clientId -o tsv)
for role in "Storage Blob Data Contributor" "Storage Queue Data Contributor"; do
  az role assignment create --assignee-object-id $ID_PRINCIPAL \
    --assignee-principal-type ServicePrincipal --role "$role" --scope $ST_ID
done
az role assignment create --assignee-object-id $ID_PRINCIPAL \
  --assignee-principal-type ServicePrincipal --role "Key Vault Secrets User" --scope $KV_ID

# ── Cosmos DB data-plane RBAC (no account keys in the app) ──────
# Built-in "Cosmos DB Built-in Data Contributor" on the read/write containers
for c in users user_emails workspaces memberships documents; do
  az cosmosdb sql role assignment create -a $COSMOS -g $RG \
    --role-definition-id 00000000-0000-0000-0000-000000000002 \
    --principal-id $ID_PRINCIPAL --scope "/dbs/taxlens/colls/$c"
done
# Custom append-only role for audit_log: create + read only, no replace/upsert/delete
# (infra/audit-role.json in the repo)
AUDIT_ROLE=$(az cosmosdb sql role definition create -a $COSMOS -g $RG \
  -b @infra/audit-role.json --query name -o tsv)
az cosmosdb sql role assignment create -a $COSMOS -g $RG \
  --role-definition-id $AUDIT_ROLE --principal-id $ID_PRINCIPAL \
  --scope "/dbs/taxlens/colls/audit_log"
# readMetadata at account scope (infra/metadata-role.json): the SDK reads the account when it
# connects, which container-scoped roles don't cover
META_ROLE=$(az cosmosdb sql role definition create -a $COSMOS -g $RG \
  -b @infra/metadata-role.json --query name -o tsv)
az cosmosdb sql role assignment create -a $COSMOS -g $RG \
  --role-definition-id $META_ROLE --principal-id $ID_PRINCIPAL --scope "/"
# Yourself, account-wide, so scripts/create_user.py works with your `az login`
az cosmosdb sql role assignment create -a $COSMOS -g $RG \
  --role-definition-id 00000000-0000-0000-0000-000000000002 \
  --principal-id $ME --scope "/"

# ── Container Apps environment ─────────────────────────────────
az containerapp env create -n $ENV -g $RG -l $LOC

KVURL="https://$KV.vault.azure.net/secrets"
SECRETS=(
  "pinecone-api-key=keyvaultref:$KVURL/pinecone-api-key,identityref:$ID_RES"
  "jwt-secret=keyvaultref:$KVURL/jwt-secret,identityref:$ID_RES"
  "google-api-key=keyvaultref:$KVURL/google-api-key,identityref:$ID_RES"
  "groq-api-key=keyvaultref:$KVURL/groq-api-key,identityref:$ID_RES"
  "langsmith-api-key=keyvaultref:$KVURL/langsmith-api-key,identityref:$ID_RES"
  "storage-conn=keyvaultref:$KVURL/storage-conn,identityref:$ID_RES"
)
ENVVARS=(
  APP_ENV=prod
  DB_BACKEND=cosmos
  COSMOS_ENDPOINT=$COSMOS_ENDPOINT
  COSMOS_DATABASE=taxlens
  VECTOR_BACKEND=pinecone
  PINECONE_INDEX=taxlens-prod
  PINECONE_API_KEY=secretref:pinecone-api-key
  JWT_SECRET=secretref:jwt-secret
  GOOGLE_API_KEY=secretref:google-api-key
  GROQ_API_KEY=secretref:groq-api-key
  LANGSMITH_API_KEY=secretref:langsmith-api-key
  AZURE_STORAGE_ACCOUNT_URL=https://$ST.blob.core.windows.net
  AZURE_STORAGE_QUEUE_URL=https://$ST.queue.core.windows.net
  AZURE_CLIENT_ID=$ID_CLIENT
  LLM_PROVIDER=gemini
  LLM_MODEL=gemini-2.5-flash
  EMBEDDING_THREADS=1               # = --cpu: ONNX would otherwise start one thread per host core
)

# ── API ─────────────────────────────────────────────────────────
az containerapp create -n ca-taxlens-api -g $RG --environment $ENV \
  --image $IMAGE --user-assigned $ID_RES \
  --ingress external --target-port 8000 \
  --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1 \
  --secrets "${SECRETS[@]}" --env-vars "${ENVVARS[@]}" TRUSTED_PROXY_HOPS=1   # rate limits, docs/07 § 7.4
# If the GHCR package is private add:
#   --registry-server ghcr.io --registry-username <user> --registry-password <PAT with read:packages>

# ── Indexer job (event-driven, KEDA azure-queue scaler) ─────────
az containerapp job create -n caj-taxlens-indexer -g $RG --environment $ENV \
  --trigger-type Event \
  --replica-timeout 14400 --replica-retry-limit 0 --replica-completion-count 1 --parallelism 1 \
  --min-executions 0 --max-executions 3 --polling-interval 30 \
  --scale-rule-name ingest-queue --scale-rule-type azure-queue \
  --scale-rule-metadata "accountName=$ST" "queueName=ingest-jobs" "queueLength=1" \
  --scale-rule-auth "connection=storage-conn" \
  --image $IMAGE --user-assigned $ID_RES \
  --cpu 1 --memory 2Gi \
  --secrets "${SECRETS[@]}" --env-vars "${ENVVARS[@]}" \
  --command "python" --args "-m" "taxlens.worker.indexer" "--once"

echo "API: https://$(az containerapp show -n ca-taxlens-api -g $RG --query properties.configuration.ingress.fqdn -o tsv)/docs"
```

Notes:

- **No migrations in the cloud.** Cosmos DB is schemaless, and this script creates the containers.
  Item shapes are versioned with `schema_version`. The repository upgrades old items when it reads
  them, and you can add a one-off backfill script if a change really needs it. Alembic is only
  for the local/CI SQLite schema.
- **Cosmos auth:** the app uses `DefaultAzureCredential(managed_identity_client_id=AZURE_CLIENT_ID)`
  when `COSMOS_KEY` is unset. The SDK reads the account metadata when it connects, so the identity
  also holds a readMetadata-only role at scope `/` (`infra/metadata-role.json`).
- **First admin user:** `DB_BACKEND=cosmos COSMOS_ENDPOINT=... uv run python scripts/create_user.py --email you@example.com --admin`
  from your laptop. It authenticates with your `az login`, using the role assigned to `$ME` above.
- **Scaler auth:** newer Container Apps CLI versions can authenticate KEDA scale rules with a managed
  identity (`--scale-rule-identity`). If yours supports it, use that and delete the `storage-conn`
  secret.
- **Storage clients in code:** if `AZURE_STORAGE_CONNECTION_STRING` is set, use it (Azurite).
  Otherwise use `DefaultAzureCredential(managed_identity_client_id=AZURE_CLIENT_ID)` with the
  account URLs.
- **Bulk-loading the public corpus:**
  `az storage blob upload-batch -d documents --destination-path public/ -s data/raw --account-name $ST --auth-mode login`
  Each file triggers Event Grid → queue → indexer job.

## 8.3 GitHub → Azure with OIDC (no stored Azure secrets)

```bash
APP_ID=$(az ad app create --display-name gh-taxlens-deploy --query appId -o tsv)
az ad sp create --id $APP_ID
SUB=$(az account show --query id -o tsv)
az role assignment create --assignee $APP_ID --role Contributor \
  --scope /subscriptions/$SUB/resourceGroups/rg-taxlens
az ad app federated-credential create --id $APP_ID --parameters '{
  "name": "gh-main",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:<github-user>/TaxLens:environment:production",
  "audiences": ["api://AzureADTokenExchange"]
}'
```

GitHub repository settings (step by step, with checks: [runbook](runbook.md) § 3.1):

- **Environment** `production`, with yourself as required reviewer if you want a manual approval
  before deploys. Its secrets: `AZURE_CLIENT_ID` (= `$APP_ID`), `AZURE_TENANT_ID`,
  `AZURE_SUBSCRIPTION_ID`, and `SMOKE_TOKEN`, an `ask`-only token of a smoke-test service account
  (`scripts/issue_token.py`, runbook § 3.2)
- **Repository secrets** for the eval workflows: `GOOGLE_API_KEY`, `GROQ_API_KEY`,
  `PINECONE_API_KEY` (all three: `ci.yml`'s `eval` job and `update-baseline.yml`), plus
  `LANGSMITH_API_KEY` (`nightly-eval.yml`). Optional: `BASELINE_PR_TOKEN` (§ 8.6)
- **GHCR:** the `taxlens` package gives this repository *Write* under *Manage Actions access*,
  and stays public
- **Branch protection** on `main`: require PRs and the `lint-test`, `gitleaks` and `eval`
  checks. Make `eval` required only once its secrets are set, it has passed once, and the
  repository variable `EVAL_REQUIRED=true` is set: a skipped job counts as passed, so without
  the variable a deleted key would quietly turn the gate off

## 8.4 Pipeline: `.github/workflows/ci.yml`

The listing below is the target. The workflow in the repo runs `lint-test`, `gitleaks`, `cosmos`
(the repository contract tests on the emulator), `dependency-audit` (§ 8.7), `eval` and
`docker-image` on every PR, then
`build → deploy → smoke`. Where it differs from the outline:

- A small `eval-keys` job checks the three secrets first. While any is missing (the keys are
  added at the end of the build, issue #29) it passes with a notice naming them, and `eval` is
  skipped, so PRs stay green and `build` still runs. With the repository variable
  `EVAL_REQUIRED=true`, a missing key fails `eval-keys` instead. Once the secrets exist, `eval`
  runs with no further change.
- `eval` needs `lint-test` (one job: lint and tests together) and `eval-keys`. Its namespace
  prefix is `ci-<run_id>-<run_attempt>-`, so a re-run never meets the first attempt's vectors. It
  makes sure the
  `taxlens-ci` index exists (`scripts/init_pinecone.py`, a no-op once it does); it caches the
  FastEmbed models as well as the corpus (keyed on `data/sources.yaml` and `eval/subsets.yaml`),
  so a cache hit downloads nothing. `scripts/cleanup_pinecone.py` refuses an empty prefix and any
  prefix that could match `public` or `ws-` namespaces, so a broken variable can't empty a real
  index.
- The PR comment is found by a `<!-- taxlens-eval -->` marker and the `github-actions[bot]`
  author, then edited with the REST API (`gh api`), not with `gh pr comment --edit-last`, which
  edits the token user's last comment whichever workflow wrote it. A run that stops before the
  gate still comments ("did not finish"). The artifact is `eval-results`
  (`results.json` + `summary.md`).
- `build` needs `lint-test`, `gitleaks`, `docker-image` and `eval` (`if: !cancelled() &&
  !failure()`, so a fork PR or a run without the keys, where `eval` is skipped, still builds). A failed gate therefore never
  reaches `deploy`. `docker-image` tests the image and fills the GHA layer cache that `build`
  reuses. On `main` `build` skips the push when `sha-<sha>` is already in GHCR (a re-run deploys
  the same bits), and fails if the package can't be pulled anonymously.
- `deploy` runs only with the repository variable `DEPLOY_ENABLED=true`; without it `deploy` and
  `smoke` are skipped, so the project needs no Azure account (`docker compose` runs it locally).
- `deploy` names come from repository variables (`AZURE_RESOURCE_GROUP`, `API_APP`, `INDEXER_JOB`)
  with the defaults above. After the two updates it waits until the latest revision is the latest
  *ready* one and active, and checks that it and the job run exactly the SHA image. Deploys queue
  (`concurrency: deploy-production`), and only PR runs cancel each other.
- `smoke` is its own job: `scripts/smoke.sh` with `SMOKE_TOKEN` polls `/ready` for up to 3 minutes,
  checks `/health`, and asks one question as the smoke-test account.
- `/ready` (docs/05 § 5.7) checks the repository, Pinecone, the blob container and the models,
  so a revision that can't reach a dependency fails the smoke test, not the first user.

```yaml
name: ci

on:
  pull_request:
  push:
    branches: [main]

concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true

permissions:
  contents: read

env:
  PYTHON_VERSION: "3.12"

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with: { enable-cache: true }
      - run: uv sync --frozen
      - run: uv run ruff check .
      - run: uv run ruff format --check .
      - run: uv run mypy taxlens

  test:
    needs: lint
    runs-on: ubuntu-latest
    env:
      APP_ENV: ci
      DB_BACKEND: sqlite
      SQLITE_PATH: var/ci.db
      PHOENIX_COLLECTOR_ENDPOINT: ""
      # unit tests use FakeVectorStore; tests marked `integration` are skipped without PINECONE_API_KEY
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with: { enable-cache: true }
      - run: uv sync --frozen
      - run: uv run alembic upgrade head
      - run: uv run pytest --cov=taxlens --cov-report=term --cov-fail-under=70

  eval:
    needs: test
    # Fork PRs don't get secrets, so skip the eval there instead of failing
    if: github.event_name == 'push' || github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write
    env:
      APP_ENV: ci
      DB_BACKEND: sqlite
      SQLITE_PATH: var/ci.db
      PHOENIX_COLLECTOR_ENDPOINT: ""
      VECTOR_BACKEND: pinecone
      PINECONE_INDEX: taxlens-ci
      PINECONE_NAMESPACE_PREFIX: ci-${{ github.run_id }}-     # isolates parallel runs
      PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
      GOOGLE_API_KEY: ${{ secrets.GOOGLE_API_KEY }}
      GROQ_API_KEY: ${{ secrets.GROQ_API_KEY }}
      LANGSMITH_API_KEY: ${{ secrets.LANGSMITH_API_KEY }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with: { enable-cache: true }
      - run: uv sync --frozen
      - uses: actions/cache@v4
        with:
          path: data/eval_corpus
          key: eval-corpus-${{ hashFiles('data/sources.yaml') }}
      - run: uv run python scripts/download_sources.py --subset ci --dest data/eval_corpus
      - run: uv run alembic upgrade head
      - run: uv run python scripts/seed_index.py data/eval_corpus --wait   # polls describe_index_stats
      - run: uv run python -m eval.run_eval --subset ci --out eval/results.json
      - name: Gate
        run: uv run python eval/check_thresholds.py eval/results.json
      - name: Publish summary
        if: always()
        run: cat eval/summary.md >> "$GITHUB_STEP_SUMMARY"
      - name: Comment on PR
        if: always() && github.event_name == 'pull_request'
        run: gh pr comment ${{ github.event.pull_request.number }} --body-file eval/summary.md --edit-last || gh pr comment ${{ github.event.pull_request.number }} --body-file eval/summary.md
        env: { GH_TOKEN: "${{ github.token }}" }
      - uses: actions/upload-artifact@v4
        if: always()
        with: { name: eval-results, path: eval/results.json }
      - name: Delete this run's Pinecone namespaces
        if: always()
        run: uv run python scripts/cleanup_pinecone.py --prefix "$PINECONE_NAMESPACE_PREFIX"

  build:
    needs: eval
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v4
      - uses: docker/setup-buildx-action@v3
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - id: meta
        uses: docker/metadata-action@v5          # lower-cases the image name for GHCR
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=sha,format=long
            type=raw,value=latest,enable=${{ github.ref == 'refs/heads/main' }}
      - uses: docker/build-push-action@v6
        with:
          context: .
          push: ${{ github.ref == 'refs/heads/main' }}
          tags: ${{ steps.meta.outputs.tags }}
          cache-from: type=gha
          cache-to: type=gha,mode=max

  deploy:
    needs: build
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    environment: production
    permissions:
      contents: read
      id-token: write                            # OIDC
    steps:
      - uses: azure/login@v2
        with:
          client-id: ${{ secrets.AZURE_CLIENT_ID }}
          tenant-id: ${{ secrets.AZURE_TENANT_ID }}
          subscription-id: ${{ secrets.AZURE_SUBSCRIPTION_ID }}
      - name: Deploy new image
        run: |
          IMAGE=ghcr.io/$(echo "${{ github.repository }}" | tr '[:upper:]' '[:lower:]'):sha-${{ github.sha }}
          az containerapp update     -n ca-taxlens-api      -g rg-taxlens --image "$IMAGE"
          az containerapp job update -n caj-taxlens-indexer -g rg-taxlens --image "$IMAGE"
      - name: Smoke test
        run: |
          FQDN=$(az containerapp show -n ca-taxlens-api -g rg-taxlens --query properties.configuration.ingress.fqdn -o tsv)
          for i in $(seq 1 20); do curl -fsS "https://$FQDN/ready" && exit 0; sleep 10; done
          exit 1
```

Points to explain in an interview:

1. The **eval job is a required status check**, so a PR that drops `hit@5` below 0.85, or drops more
   than 3 points from the baseline, cannot be merged.
2. The PR gets a **comment with the metrics table**, so reviewers see the quality impact next to the diff.
3. Images are tagged with the **commit SHA**. A rollback is
   `az containerapp update --image ...:sha-<previous>` or reactivating the previous revision.
4. **No Azure credentials in GitHub**: OIDC tokens are issued per run and scoped to the
   `production` environment.

### Free-tier cost of one eval run

Measured from the code; the live numbers go in the runbook's *Measured* table after the first run.

| Resource | One CI-subset run (`eval` job) | Free allowance |
|---|---|---|
| Pinecone writes | 1,600 chunks seeded (ita-2025 1,149, CGST Act 273, 9 notifications 178), about 4–5 KB each (384 floats + SPLADE + ~1.5 KB of text and metadata) ≈ 7–8 k write units (an estimate), in about 25 upsert requests (up to 100 records each, one batch set per document) | Starter: 2 M WU / month ≈ 250 runs |
| Pinecone reads | 41 questions × 1–2 queries (2 when the question names a section) on a ~10 MB namespace, plus `describe_index_stats` polls: well under 1 k read units | Starter: 1 M RU / month |
| Pinecone namespaces | 1 per run (`ci-<run>-<attempt>-public`), deleted at the end | Starter: 100 per index |
| Gemini (`LLM_MODEL`) | about 80 calls: the router and the answer (or calc extraction) for each of 41 questions; out-of-scope questions may stop after the router | per-project daily limit: check AI Studio, it has changed several times |
| Groq (`JUDGE_MODEL`) | 41 judge calls, plus any Gemini fallbacks | free plan daily request and token limits: check the Groq console |
| LangSmith | none (the PR run is local) | Developer plan |

So one PR push costs about **120 LLM calls**, and the `push` to `main` after the merge runs the
gate once more. If a free tier's daily limit is hit, the run's errors rise past
`max_error_rate` and the gate fails: shrink `ci:` in `eval/subsets.yaml` to about 25 questions
(keep every category), and push less often while a PR is in review (each push re-runs the job).

## 8.5 Nightly eval (`.github/workflows/nightly-eval.yml`)

On `schedule: - cron: "30 20 * * *"` (02:00 IST) and `workflow_dispatch`, two jobs:

- `eval`: the corpus is every source in `data/sources.yaml` that downloads without a manual step,
  seeded into `nightly-<run_id>-<attempt>-` namespaces of `taxlens-ci`; then
  `scripts/upload_golden_to_langsmith.py` (skipped when the dataset holds this golden version),
  and `run_eval --subset all --langsmith --experiment nightly-${{ github.run_number }}`. The
  threshold table goes to the job summary but doesn't fail the job: the nightly run never blocks
  anything, it builds the trend line for the README. The hand-saved sources (the Income-tax Act,
  1961 and the CBDT circulars) aren't in CI, so their questions score low there: compare nightly
  runs with each other, not with the gate.
- `cosmos`: the repository contract tests against the Cosmos DB emulator (`pytest -m cosmos`),
  since `vnext-latest` moves without a PR.

Free tier: the full set is about 2.5× a CI run (~300 LLM calls) and one LangSmith trace per
question (~3,000 a month). To spare a daily limit, run the CI subset instead: the dispatch input
`subset`, or the repository variable `NIGHTLY_EVAL_SUBSET=ci` for the scheduled runs.

## 8.6 Updating the baseline (`.github/workflows/update-baseline.yml`)

Run by hand on `main` (Actions → update-baseline → Run workflow). It runs the CI subset as the gate
does (`baseline-<run_id>-` namespaces), compares it with the current baseline for the PR body
(report only), writes `eval/baseline.json` with the run's `meta` and `summary` (not the
per-question answers), and opens a PR titled `chore(eval): update baseline` from
`chore/eval-baseline-<run_id>`. The baseline therefore only changes through a reviewed PR.

Two settings it depends on:

- *Settings → Actions → General → Allow GitHub Actions to create and approve pull requests*, or
  `gh pr create` is refused.
- A PR opened with `GITHUB_TOKEN` starts no workflows, so its `eval` check would never report.
  Either store a fine-grained token (this repository; *Contents* and *Pull requests*: read and
  write) as the secret `BASELINE_PR_TOKEN`, which the workflow then uses to open the PR, or
  close and reopen the PR by hand to start CI.

## 8.7 Dependencies: `pip-audit` and Dependabot

- The `dependency-audit` job exports the runtime packages from `uv.lock` and runs `pip-audit` on
  them. Findings are a warning and a table in the job summary, never a failure: an advisory
  published today shouldn't block an unrelated PR. Once the list stays empty, make it blocking.
- `.github/dependabot.yml` opens PRs every Monday for `uv` (`pyproject.toml` + `uv.lock`) and for
  GitHub Actions. Minor and patch updates are grouped into one PR each, because every PR costs an
  eval run. Security updates also need *Settings → Code security → Dependabot security updates*.
- **Dependabot runs don't see the Actions secrets.** Add `PINECONE_API_KEY`, `GOOGLE_API_KEY` and
  `GROQ_API_KEY` under *Settings → Secrets and variables → Dependabot* as well; until then `eval`
  is skipped on its PRs (and `eval-keys` fails with `EVAL_REQUIRED=true`). Merge only the ones
  whose `eval` check passed.
- When a PR changes a version range in `pyproject.toml`, `test_workflows.py` fails until
  `requirements.txt` says the same.

## 8.8 Cold start and image size

The API scales to zero, so a visitor after a quiet spell waits for: Azure to place a replica and
pull the image, Python to import the app, and the models to load (BGE, SPLADE, spaCy).

- **The image is three stages** (`Dockerfile`): only the venv and the models are copied into the
  last one. Before day 24 uv's download cache, a second copy of every package, was in the
  dependency layer.
- **Warm-up** (`taxlens/warmup.py`, on with `WARM_UP=true` in the image): a background thread loads
  everything lazy when the server starts. `/health` answers meanwhile. `load_once` makes a request
  that arrives first wait for the same load; a second load would double the memory.
- **`EMBEDDING_THREADS` must equal the replica's CPUs** (`infra/deploy.sh` sets both to 1). ONNX
  Runtime counts the host's cores, and the extra threads only fight over the one CPU.

Measured on 2026-12-14. Containers: a GitHub runner with Azure's limits (`--cpus 1 --memory 2g`),
[run](https://github.com/Sam15b/TaxLens/actions/runs/49269316869), median of 3. First question: a
laptop, the real API with a fake LLM server, `/ask` 10 s after signing in, median of 3.

| | before | after |
|---|---:|---:|
| Compressed image, what a node pulls | 1,245 MB | 917 MB |
| Image on disk | 3.95 GB | 2.64 GB |
| Container start → `/health` | 2.0 s | 2.1 s |
| Container start → models loaded in `/ready` | 3.3 s | 3.5 s |
| First `/ask` after a wake-up | 7.1 s | 3.6 s |
| Indexer, 16 full-size chunks in 2 GiB | killed (out of memory) | 1.58 GB peak, 0.72 s per chunk |

Container start itself didn't get faster: imports and model loads were already only about 3 s on
this hardware. What changed is the pull and who waits for the loads. The real cold start, with
Azure's scheduling and pull, goes into the [runbook](runbook.md#measured) after the first
deployment. CI repeats the container rows for every PR (`scripts/measure_image.sh`, in the
`docker-image` job's summary) and fails if the indexer no longer fits its memory.
