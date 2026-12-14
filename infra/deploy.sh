#!/usr/bin/env bash
# TaxLens Azure provisioning (docs/08-deployment-cicd.md § 8.1–8.2). Run it in Git Bash or WSL
# after `az login`:
#
#   infra/deploy.sh                 every step below, in order
#   infra/deploy.sh storage         only the steps named
#
# Steps: providers storage eventgrid cosmos keyvault identity environment api indexer summary
#   check-eventgrid  (not in the default run) uploads a probe file to documents/public/, waits for
#                    its message on ingest-jobs, then deletes both. Run it before the indexer step
#                    (or after deleting the job), or the job may take the message first.
#   check-api        (not in the default run) calls https://<api fqdn>/health until it answers,
#                    which includes the cold start of a scaled-to-zero app.
#
# The Container Apps run IMAGE (default ghcr.io/sam15b/taxlens:manual-1, which must be public:
# scripts/publish_image.ps1). For an existing app or job, a re-run only changes its image, and only
# when IMAGE differs; change anything else with az containerapp update (docs/runbook.md).
#
# Every step looks before it creates, so the script is safe to run again: a re-run only adds what is
# missing. Names come from infra/config.env (copy infra/config.env.example; it is gitignored).
set -euo pipefail

# Git Bash rewrites arguments that start with "/" into Windows paths before az sees them, which
# breaks ARM ids and Cosmos scopes such as /dbs/taxlens. Turn that off (no effect elsewhere).
export MSYS_NO_PATHCONV=1

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=${CONFIG:-$HERE/config.env}
RETRY_WAIT=${RETRY_WAIT:-15}
PROBE_WAIT=${PROBE_WAIT:-5}
CHECK_TRIES=${CHECK_TRIES:-20}
CURL=${CURL:-curl}

log() { printf '\n== %s\n' "$*"; }
ok() { printf '   %s\n' "$*"; }
warn() { printf '   WARNING: %s\n' "$*" >&2; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

[[ -f $CONFIG ]] || die "missing $CONFIG: copy infra/config.env.example to infra/config.env and set SUFFIX"
# shellcheck source=/dev/null
source "$CONFIG"

: "${SUFFIX:?set SUFFIX in $CONFIG}"
[[ $SUFFIX =~ ^[[:lower:][:digit:]]{3,8}$ ]] || die "SUFFIX must be 3-8 lowercase letters or digits, got '$SUFFIX'"
LOC=${LOC:-centralindia}
RG=${RG:-rg-taxlens}
ST=${ST:-sttaxlens$SUFFIX}

# Names the app expects (taxlens/config.py).
BLOB_CONTAINER=documents
INGEST_QUEUE=ingest-jobs
POISON_QUEUE=ingest-poison
EVENT_SUBSCRIPTION=blob-created-to-queue

COSMOS=${COSMOS:-cosmos-taxlens-$SUFFIX}
COSMOS_DATABASE=${COSMOS_DATABASE:-taxlens}
# true: the free tier (1000 RU/s + 25 GB, one account per subscription). false: serverless.
COSMOS_FREE_TIER=${COSMOS_FREE_TIER:-true}
# Container name:partition key. Must equal CONTAINERS in taxlens/storage/cosmos_repo.py
# (tests/unit/test_deploy_script.py checks it). No unique key policies: uniqueness comes from ids.
COSMOS_CONTAINERS=(
  users:/id
  user_emails:/id
  workspaces:/id
  memberships:/user_id
  documents:/workspace_id
  audit_log:/workspace_id
)

ID=${ID:-id-taxlens}
# Cosmos DB Built-in Data Contributor (read, write, delete items).
COSMOS_CONTRIBUTOR=00000000-0000-0000-0000-000000000002

KV=${KV:-kv-taxlens-$SUFFIX}
# Vault secret:environment variable it comes from. jwt-secret is generated in the vault and
# storage-conn is read from the storage account, so neither needs a variable.
KV_API_KEYS=(
  google-api-key:GOOGLE_API_KEY
  groq-api-key:GROQ_API_KEY
  pinecone-api-key:PINECONE_API_KEY
  langsmith-api-key:LANGSMITH_API_KEY
)

# Container Apps (consumption plan, inside the monthly free grant while idle at zero replicas).
CAE=${CAE:-cae-taxlens}
API_APP=${API_APP:-ca-taxlens-api}
IMAGE=${IMAGE:-ghcr.io/sam15b/taxlens:manual-1}
PINECONE_INDEX=${PINECONE_INDEX:-taxlens-prod}
# log-analytics: the environment makes a Log Analytics workspace (5 GB/month free ingestion) so
# logs outlive replicas. none: only live log streaming, no workspace.
CONTAINERAPPS_LOGS=${CONTAINERAPPS_LOGS:-log-analytics}
# Vault secrets the API reads, each as the variable its name gives (jwt-secret -> JWT_SECRET).
API_SECRETS=(jwt-secret pinecone-api-key google-api-key groq-api-key langsmith-api-key)
INDEXER_JOB=${INDEXER_JOB:-caj-taxlens-indexer}
# The indexer embeds locally and calls no LLM: it needs Pinecone, and a JWT secret only because
# APP_ENV=prod refuses to start without one. storage-conn authenticates just the KEDA scaler.
INDEXER_SECRETS=(jwt-secret pinecone-api-key)

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# ── Helpers ─────────────────────────────────────────────────────────
# az prints CRLF on Windows: strip the CR from every value we capture.
azv() { az "$@" | tr -d '\r'; }

# True when a show/exists lookup finds the resource. Its output is discarded.
found() { az "$@" --only-show-errors -o none >/dev/null 2>&1; }

# A local path in the form az understands (az is a Windows program under Git Bash).
winpath() {
  if command -v cygpath >/dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi
}

# retry <tries> <command...>: new role assignments take a minute or two to apply.
retry() {
  local tries=$1 i
  shift
  for ((i = 1; i <= tries; i++)); do
    if "$@"; then return 0; fi
    if ((i < tries)); then
      ok "not allowed yet (role assignments still propagating?); retrying in ${RETRY_WAIT}s"
      sleep "$RETRY_WAIT"
    fi
  done
  return 1
}

# Your user object id, for your own data roles (read once).
ME=
load_me() {
  [[ -n $ME ]] || ME=$(azv ad signed-in-user show --query id -o tsv) ||
    die "could not read your user object id: sign in as a user with az login"
}

# ensure_role <object id> <User|ServicePrincipal> <role name> <scope>
ensure_role() {
  local oid=$1 type=$2 role=$3 scope=$4 n
  n=$(azv role assignment list --role "$role" --scope "$scope" \
    --query "length([?principalId=='$oid'])" -o tsv)
  if [[ $n == 0 ]]; then
    az role assignment create --assignee-object-id "$oid" --assignee-principal-type "$type" \
      --role "$role" --scope "$scope" -o none
    ok "assigned $role"
  else
    ok "$role already assigned"
  fi
}

st_id() { azv storage account show -n "$ST" -g "$RG" --query id -o tsv; }
kv_id() { azv keyvault show -n "$KV" --query id -o tsv; }

# ── Steps ───────────────────────────────────────────────────────────
step_providers() {
  log "Resource providers and resource group $RG"
  local ns
  for ns in Microsoft.Storage Microsoft.EventGrid Microsoft.DocumentDB Microsoft.KeyVault \
    Microsoft.ManagedIdentity Microsoft.App Microsoft.OperationalInsights; do
    if [[ $(azv provider show --namespace "$ns" --query registrationState -o tsv) == Registered ]]; then
      ok "$ns registered"
    else
      az provider register --namespace "$ns" --wait -o none
      ok "$ns registered now"
    fi
  done
  if found group show -n "$RG"; then
    ok "$RG exists"
  else
    az group create -n "$RG" -l "$LOC" -o none
    ok "created $RG in $LOC"
  fi
}

ensure_blob_container() {
  local exists
  exists=$(azv storage container exists --account-name "$ST" -n "$1" --auth-mode login \
    --query exists -o tsv) || return 1
  if [[ $exists == true ]]; then
    ok "container $1 exists"
  else
    az storage container create --account-name "$ST" -n "$1" --auth-mode login -o none &&
      ok "created container $1"
  fi
}

ensure_queue() {
  local exists
  exists=$(azv storage queue exists --account-name "$ST" -n "$1" --auth-mode login \
    --query exists -o tsv) || return 1
  if [[ $exists == true ]]; then
    ok "queue $1 exists"
  else
    az storage queue create --account-name "$ST" -n "$1" --auth-mode login -o none &&
      ok "created queue $1"
  fi
}

step_storage() {
  log "Storage account $ST: container $BLOB_CONTAINER, queues $INGEST_QUEUE and $POISON_QUEUE"
  if found storage account show -n "$ST" -g "$RG"; then
    ok "$ST exists"
  else
    [[ $(azv storage account check-name -n "$ST" --query nameAvailable -o tsv) == true ]] ||
      die "the storage account name $ST is taken: choose another SUFFIX"
    az storage account create -n "$ST" -g "$RG" -l "$LOC" --sku Standard_LRS --kind StorageV2 \
      --allow-blob-public-access false --min-tls-version TLS1_2 -o none
    ok "created $ST"
  fi
  local scope
  scope=$(st_id)
  load_me
  # Your own data roles, so the CLI (--auth-mode login) and the scripts work without account keys.
  ensure_role "$ME" User "Storage Blob Data Contributor" "$scope"
  ensure_role "$ME" User "Storage Queue Data Contributor" "$scope"
  retry 12 ensure_blob_container "$BLOB_CONTAINER" || die "could not create container $BLOB_CONTAINER"
  retry 12 ensure_queue "$INGEST_QUEUE" || die "could not create queue $INGEST_QUEUE"
  retry 12 ensure_queue "$POISON_QUEUE" || die "could not create queue $POISON_QUEUE"
}

step_eventgrid() {
  log "Event Grid: BlobCreated under $BLOB_CONTAINER/public/ -> queue $INGEST_QUEUE"
  local source
  source=$(st_id)
  if found eventgrid event-subscription show --name "$EVENT_SUBSCRIPTION" --source-resource-id "$source"; then
    ok "$EVENT_SUBSCRIPTION exists"
  else
    # Creating a subscription on the account also creates its system topic. Only the public corpus
    # is routed: client uploads go through POST /ingest, which queues its own job.
    az eventgrid event-subscription create --name "$EVENT_SUBSCRIPTION" --source-resource-id "$source" \
      --endpoint-type storagequeue --endpoint "$source/queueservices/default/queues/$INGEST_QUEUE" \
      --included-event-types Microsoft.Storage.BlobCreated \
      --subject-begins-with "/blobServices/default/containers/$BLOB_CONTAINER/blobs/public/" -o none
    ok "created $EVENT_SUBSCRIPTION"
  fi
}

step_check_eventgrid() {
  log "Check: an upload to $BLOB_CONTAINER/public/ reaches $INGEST_QUEUE"
  local probe file="$TMP/probe.txt" attempt id receipt content
  probe="public/_probe-$(date +%s).txt"
  printf 'taxlens event grid probe\n' >"$file"
  az storage blob upload --account-name "$ST" -c "$BLOB_CONTAINER" -n "$probe" -f "$(winpath "$file")" \
    --auth-mode login --overwrite -o none
  ok "uploaded $probe"
  for attempt in $(seq 1 20); do
    # get, not peek: deleting a message needs its pop receipt. Messages that aren't ours become
    # visible again after 30 s. Event Grid writes each event Base64-encoded.
    while IFS=$'\t' read -r id receipt content; do
      [[ -n $id ]] || continue
      if printf '%s' "$content" | base64 -d 2>/dev/null | grep -q "$probe"; then
        az storage message delete --account-name "$ST" -q "$INGEST_QUEUE" --id "$id" \
          --pop-receipt "$receipt" --auth-mode login -o none
        az storage blob delete --account-name "$ST" -c "$BLOB_CONTAINER" -n "$probe" --auth-mode login -o none
        ok "the event arrived (attempt $attempt); deleted the message and the probe blob"
        return 0
      fi
    done < <(azv storage message get --account-name "$ST" -q "$INGEST_QUEUE" --auth-mode login \
      --num-messages 32 --visibility-timeout 30 --query "[].[id, popReceipt, content]" -o tsv)
    sleep "$PROBE_WAIT"
  done
  az storage blob delete --account-name "$ST" -c "$BLOB_CONTAINER" -n "$probe" --auth-mode login -o none
  die "no event for $probe after $((20 * PROBE_WAIT)) s: check the subscription with az eventgrid event-subscription show"
}

step_cosmos() {
  log "Cosmos DB $COSMOS: database $COSMOS_DATABASE and ${#COSMOS_CONTAINERS[@]} containers"
  local plan=(--enable-free-tier true) throughput=(--throughput 1000) taken spec name pk current
  if [[ $COSMOS_FREE_TIER != true ]]; then
    plan=(--capabilities EnableServerless)
    throughput=()
  fi
  if found cosmosdb show -n "$COSMOS" -g "$RG"; then
    ok "$COSMOS exists"
  else
    if [[ $COSMOS_FREE_TIER == true ]]; then
      taken=$(azv cosmosdb list --query "[?enableFreeTier].name" -o tsv)
      [[ -z $taken ]] || die "the Cosmos DB free tier is already used by '$taken' (one account per" \
        "subscription): delete that account, or set COSMOS_FREE_TIER=false for serverless"
    fi
    ok "creating $COSMOS (this takes several minutes)"
    az cosmosdb create -n "$COSMOS" -g "$RG" \
      --locations regionName="$LOC" failoverPriority=0 isZoneRedundant=False \
      --default-consistency-level Session "${plan[@]}" -o none
    ok "created $COSMOS"
  fi
  if found cosmosdb sql database show -a "$COSMOS" -g "$RG" -n "$COSMOS_DATABASE"; then
    ok "database $COSMOS_DATABASE exists"
  else
    # Shared throughput: the free 1000 RU/s covers every container together.
    az cosmosdb sql database create -a "$COSMOS" -g "$RG" -n "$COSMOS_DATABASE" "${throughput[@]}" -o none
    ok "created database $COSMOS_DATABASE"
  fi
  for spec in "${COSMOS_CONTAINERS[@]}"; do
    name=${spec%%:*}
    pk=${spec#*:}
    if current=$(azv cosmosdb sql container show -a "$COSMOS" -g "$RG" -d "$COSMOS_DATABASE" -n "$name" \
      --query "resource.partitionKey.paths[0]" -o tsv 2>/dev/null); then
      [[ $current == "$pk" ]] || die "container $name is partitioned by $current, not $pk; a partition" \
        "key can't change: export its data, delete the container and run this step again"
      ok "container $name ($pk) exists"
    else
      az cosmosdb sql container create -a "$COSMOS" -g "$RG" -d "$COSMOS_DATABASE" -n "$name" \
        --partition-key-path "$pk" -o none
      ok "created container $name ($pk)"
    fi
  done
}

# put_secret <name> <value>: stores the value unless the vault already holds it. The value goes
# through a private temp file, never a command line (other processes can read those) or the output.
put_secret() {
  local name=$1 value=$2 current file="$TMP/secret"
  current=$(azv keyvault secret show --vault-name "$KV" -n "$name" --query value -o tsv 2>/dev/null) ||
    current=
  if [[ -n $current && $current == "$value" ]]; then
    ok "$name unchanged"
    return 0
  fi
  (
    umask 077
    printf '%s' "$value" >"$file"
  )
  az keyvault secret set --vault-name "$KV" -n "$name" --file "$(winpath "$file")" --encoding utf-8 -o none
  rm -f "$file"
  if [[ -n $current ]]; then ok "$name updated"; else ok "$name stored"; fi
}

step_keyvault() {
  log "Key Vault $KV and its secrets"
  local deleted scope spec name var conn missing=()
  if found keyvault show -n "$KV"; then
    ok "$KV exists"
  else
    # A deleted vault keeps its name for the retention period: recover it instead of failing.
    deleted=$(azv keyvault list-deleted --resource-type vault --query "[?name=='$KV'].name" -o tsv)
    if [[ -n $deleted ]]; then
      az keyvault recover -n "$KV" -o none
      ok "recovered the soft-deleted $KV"
    else
      az keyvault create -n "$KV" -g "$RG" -l "$LOC" --enable-rbac-authorization true \
        --retention-days 7 -o none
      ok "created $KV (RBAC mode)"
    fi
  fi
  load_me
  scope=$(kv_id)
  ensure_role "$ME" User "Key Vault Secrets Officer" "$scope"
  retry 12 az keyvault secret list --vault-name "$KV" -o none || die "no access to $KV's secrets yet"

  # Generated once: replacing it would sign every user out.
  if found keyvault secret show --vault-name "$KV" -n jwt-secret; then
    ok "jwt-secret kept"
  else
    put_secret jwt-secret "$(head -c 48 /dev/urandom | base64 | tr -d '\n')"
  fi
  for spec in "${KV_API_KEYS[@]}"; do
    name=${spec%%:*}
    var=${spec#*:}
    if [[ -n ${!var:-} ]]; then
      put_secret "$name" "${!var}"
    elif found keyvault secret show --vault-name "$KV" -n "$name"; then
      ok "$name kept ($var is not set)"
    else
      missing+=("$var")
    fi
  done
  # The KEDA queue scaler of the indexer job (day 20) authenticates with a connection string.
  conn=$(azv storage account show-connection-string -n "$ST" -g "$RG" --query connectionString -o tsv)
  put_secret storage-conn "$conn"
  if ((${#missing[@]})); then
    warn "not stored, because these variables are empty: ${missing[*]}. Export them and run" \
      "'infra/deploy.sh keyvault' again before day 20: the Container Apps reference every secret."
  fi
}

# cosmos_role_definition <json file>: the id of the custom role the file defines, created if missing.
cosmos_role_definition() {
  local file=$1 name id
  name=$(sed -n 's/.*"RoleName": *"\([^"]*\)".*/\1/p' "$file")
  id=$(azv cosmosdb sql role definition list -a "$COSMOS" -g "$RG" \
    --query "[?roleName=='$name'].name | [0]" -o tsv)
  if [[ -z $id ]]; then
    id=$(azv cosmosdb sql role definition create -a "$COSMOS" -g "$RG" -b "@$(winpath "$file")" \
      --query name -o tsv)
    ok "created role $name" >&2
  else
    # Existing definitions aren't compared with the file: after editing it, run
    # az cosmosdb sql role definition update with the role's id added to the body.
    ok "role $name exists" >&2
  fi
  printf '%s' "$id"
}

# ensure_cosmos_role <principal id> <role definition id> <scope inside the account, e.g. /dbs/x>
ensure_cosmos_role() {
  local pid=$1 role=$2 scope=$3 suffix n
  # Listed scopes are full ARM ids that end with the account name and then the scope.
  suffix="/$COSMOS${scope%/}"
  n=$(azv cosmosdb sql role assignment list -a "$COSMOS" -g "$RG" \
    --query "length([?principalId=='$pid' && ends_with(roleDefinitionId, '/$role') && ends_with(scope, '$suffix')])" \
    -o tsv)
  if [[ $n == 0 ]]; then
    az cosmosdb sql role assignment create -a "$COSMOS" -g "$RG" --role-definition-id "$role" \
      --principal-id "$pid" --scope "$scope" -o none
    ok "assigned Cosmos role $role on $scope"
  else
    ok "Cosmos role $role on $scope already assigned"
  fi
}

step_identity() {
  log "Managed identity $ID and its data roles"
  local principal storage vault spec name audit metadata
  if found identity show -n "$ID" -g "$RG"; then
    ok "$ID exists"
  else
    az identity create -n "$ID" -g "$RG" -l "$LOC" -o none
    ok "created $ID"
  fi
  principal=$(azv identity show -n "$ID" -g "$RG" --query principalId -o tsv)
  storage=$(st_id)
  vault=$(kv_id)
  ensure_role "$principal" ServicePrincipal "Storage Blob Data Contributor" "$storage"
  ensure_role "$principal" ServicePrincipal "Storage Queue Data Contributor" "$storage"
  ensure_role "$principal" ServicePrincipal "Key Vault Secrets User" "$vault"

  # Cosmos DB data plane: read/write on every container but audit_log, which only gets
  # create + read (the append-only role), so the app can't rewrite or delete audit events.
  for spec in "${COSMOS_CONTAINERS[@]}"; do
    name=${spec%%:*}
    [[ $name == audit_log ]] && continue
    ensure_cosmos_role "$principal" "$COSMOS_CONTRIBUTOR" "/dbs/$COSMOS_DATABASE/colls/$name"
  done
  audit=$(cosmos_role_definition "$HERE/audit-role.json")
  ensure_cosmos_role "$principal" "$audit" "/dbs/$COSMOS_DATABASE/colls/audit_log"
  # The SDK reads the account's metadata when it connects, which container-scoped roles don't cover.
  metadata=$(cosmos_role_definition "$HERE/metadata-role.json")
  ensure_cosmos_role "$principal" "$metadata" /
  # You, account-wide, so scripts/create_user.py works with your az login.
  load_me
  ensure_cosmos_role "$ME" "$COSMOS_CONTRIBUTOR" /
}

# ── Container Apps helpers ──────────────────────────────────────────
# Settings both Container Apps share, read from what the earlier steps made (once).
ID_RES=
RUNTIME_ENV=()
load_runtime() {
  [[ -z $ID_RES ]] || return 0
  found identity show -n "$ID" -g "$RG" || die "managed identity $ID is missing: run the identity step first"
  found cosmosdb show -n "$COSMOS" -g "$RG" || die "Cosmos DB $COSMOS is missing: run the cosmos step first"
  local endpoint client
  ID_RES=$(azv identity show -n "$ID" -g "$RG" --query id -o tsv)
  client=$(azv identity show -n "$ID" -g "$RG" --query clientId -o tsv)
  endpoint=$(azv cosmosdb show -n "$COSMOS" -g "$RG" --query documentEndpoint -o tsv)
  # PHOENIX_COLLECTOR_ENDPOINT is empty: there is no Phoenix in Azure, and the default (localhost)
  # would only log export errors. Blob, queue and Cosmos use the identity (AZURE_CLIENT_ID).
  RUNTIME_ENV=(
    APP_ENV=prod
    DB_BACKEND=cosmos
    "COSMOS_ENDPOINT=$endpoint"
    "COSMOS_DATABASE=$COSMOS_DATABASE"
    "AZURE_CLIENT_ID=$client"
    "AZURE_STORAGE_ACCOUNT_URL=https://$ST.blob.core.windows.net"
    "AZURE_STORAGE_QUEUE_URL=https://$ST.queue.core.windows.net"
    VECTOR_BACKEND=pinecone
    "PINECONE_INDEX=$PINECONE_INDEX"
    PHOENIX_COLLECTOR_ENDPOINT=
    EMBEDDING_THREADS=1 # = --cpu below: more threads than CPUs make embedding 2-3x slower
  )
}

# require_secrets <name...>: stops unless the vault holds every named secret. A Key Vault
# reference to a missing secret only fails later, when the revision can't start.
require_secrets() {
  local have name missing=()
  have=$(azv keyvault secret list --vault-name "$KV" --query "[].name" -o tsv) ||
    die "can't list the secrets of $KV: run the keyvault step first"
  for name in "$@"; do
    grep -qx -- "$name" <<<"$have" || missing+=("$name")
  done
  ((${#missing[@]} == 0)) || die "$KV has no ${missing[*]}: export the API keys (see" \
    "infra/config.env.example) and run 'infra/deploy.sh keyvault' first"
}

# kv_ref <secret>: a Container Apps secret that the identity reads from the vault at runtime (the
# latest version), so no secret value passes through this script or the app's configuration.
kv_ref() { printf '%s=keyvaultref:https://%s.vault.azure.net/secrets/%s,identityref:%s' "$1" "$KV" "$1" "$ID_RES"; }

# secret_env <secret>: the variable the app reads it from: jwt-secret -> JWT_SECRET=secretref:jwt-secret
secret_env() {
  local var=${1^^}
  printf '%s=secretref:%s' "${var//-/_}" "$1"
}

# ensure_image <name> <az command words>: an existing app or job runs IMAGE.
ensure_image() {
  local name=$1 current
  shift
  current=$(azv "$@" show -n "$name" -g "$RG" --query "properties.template.containers[0].image" -o tsv)
  if [[ $current == "$IMAGE" ]]; then
    ok "$name runs $IMAGE"
  else
    az "$@" update -n "$name" -g "$RG" --image "$IMAGE" -o none
    ok "$name: image $current -> $IMAGE (new revision)"
  fi
}

api_fqdn() { azv containerapp show -n "$API_APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv; }

step_environment() {
  log "Container Apps environment $CAE"
  local logs=()
  if found containerapp env show -n "$CAE" -g "$RG"; then
    ok "$CAE exists"
    return 0
  fi
  [[ $CONTAINERAPPS_LOGS == none ]] && logs=(--logs-destination none)
  ok "creating $CAE (this takes a few minutes)"
  az containerapp env create -n "$CAE" -g "$RG" -l "$LOC" "${logs[@]}" -o none
  ok "created $CAE (logs: $CONTAINERAPPS_LOGS)"
}

step_api() {
  log "API app $API_APP"
  local secrets=() envs=() name
  if found containerapp show -n "$API_APP" -g "$RG"; then
    ok "$API_APP exists"
    ensure_image "$API_APP" containerapp
    return 0
  fi
  found containerapp env show -n "$CAE" -g "$RG" || die "environment $CAE is missing: run the environment step first"
  require_secrets "${API_SECRETS[@]}"
  load_runtime
  envs=("${RUNTIME_ENV[@]}")
  for name in "${API_SECRETS[@]}"; do
    secrets+=("$(kv_ref "$name")")
    envs+=("$(secret_env "$name")")
  done
  # The ingress is one proxy: rate limits count the client address it appends to X-Forwarded-For.
  envs+=(TRUSTED_PROXY_HOPS=1)
  # min 0 / max 1 replicas: no cost while idle (the first request after that is a cold start),
  # one replica stays inside the free grant, and the in-memory rate limits are exact. 1 CPU / 2 GiB fits the embedding models.
  az containerapp create -n "$API_APP" -g "$RG" --environment "$CAE" --image "$IMAGE" \
    --user-assigned "$ID_RES" --ingress external --target-port 8000 \
    --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1 \
    --secrets "${secrets[@]}" --env-vars "${envs[@]}" -o none
  ok "created $API_APP: https://$(api_fqdn)/docs"
}

step_indexer() {
  log "Indexer job $INDEXER_JOB, started by messages on $INGEST_QUEUE"
  local secrets=() envs=() name
  if found containerapp job show -n "$INDEXER_JOB" -g "$RG"; then
    ok "$INDEXER_JOB exists"
    ensure_image "$INDEXER_JOB" containerapp job
    return 0
  fi
  found containerapp env show -n "$CAE" -g "$RG" || die "environment $CAE is missing: run the environment step first"
  require_secrets "${INDEXER_SECRETS[@]}" storage-conn
  load_runtime
  envs=("${RUNTIME_ENV[@]}")
  for name in "${INDEXER_SECRETS[@]}"; do
    secrets+=("$(kv_ref "$name")")
    envs+=("$(secret_env "$name")")
  done
  secrets+=("$(kv_ref storage-conn)") # the scaler's only: no variable, the worker uses the identity
  # KEDA looks at the queue every 30 s and starts one execution per waiting message, at most 2 at
  # once. Each runs taxlens-indexer (the worker with --once: drain the queue, then exit), so idle
  # costs nothing. A job the worker fails on stays on the queue and comes back after its
  # visibility timeout (poison after 5 tries), so a failed execution isn't retried (limit 0).
  # 14400 s leaves room for the biggest Act: 2,035 chunks at 2-3 s each on one CPU.
  az containerapp job create -n "$INDEXER_JOB" -g "$RG" --environment "$CAE" \
    --trigger-type Event --replica-timeout 14400 --replica-retry-limit 0 \
    --replica-completion-count 1 --parallelism 1 \
    --min-executions 0 --max-executions 2 --polling-interval 30 \
    --scale-rule-name ingest-queue --scale-rule-type azure-queue \
    --scale-rule-metadata "accountName=$ST" "queueName=$INGEST_QUEUE" queueLength=1 \
    --scale-rule-auth connection=storage-conn \
    --image "$IMAGE" --mi-user-assigned "$ID_RES" --cpu 1 --memory 2Gi \
    --secrets "${secrets[@]}" --env-vars "${envs[@]}" \
    --command taxlens-indexer -o none
  ok "created $INDEXER_JOB"
}

step_check_api() {
  log "Check: $API_APP answers /health"
  local fqdn attempt start=$SECONDS
  found containerapp show -n "$API_APP" -g "$RG" || die "$API_APP is missing: run the api step first"
  fqdn=$(api_fqdn)
  for attempt in $(seq 1 "$CHECK_TRIES"); do
    if "$CURL" -fsS --max-time 60 "https://$fqdn/health" >/dev/null 2>&1; then
      ok "https://$fqdn/health answered after $((SECONDS - start)) s (attempt $attempt, cold start included)"
      ok "API docs: https://$fqdn/docs"
      return 0
    fi
    sleep "$PROBE_WAIT"
  done
  die "https://$fqdn/health didn't answer in $((SECONDS - start)) s: see" \
    "az containerapp logs show -n $API_APP -g $RG --type system"
}

step_summary() {
  log "Resources in $RG"
  az resource list -g "$RG" -o table
  if found containerapp show -n "$API_APP" -g "$RG"; then
    printf '\nAPI: https://%s/docs (image %s)\n' "$(api_fqdn)" \
      "$(azv containerapp show -n "$API_APP" -g "$RG" --query "properties.template.containers[0].image" -o tsv)"
  fi
  if found containerapp job show -n "$INDEXER_JOB" -g "$RG"; then
    printf '\nLatest executions of %s:\n' "$INDEXER_JOB"
    az containerapp job execution list -n "$INDEXER_JOB" -g "$RG" \
      --query "[0:5].{name: name, status: properties.status, started: properties.startTime}" -o table |
      sed 's/^/  /'
  fi
  printf '\nWhat the Container Apps are configured with:\n'
  if found cosmosdb show -n "$COSMOS" -g "$RG"; then
    printf '  COSMOS_ENDPOINT=%s\n' "$(azv cosmosdb show -n "$COSMOS" -g "$RG" --query documentEndpoint -o tsv)"
    printf '  COSMOS_DATABASE=%s\n' "$COSMOS_DATABASE"
  fi
  printf '  AZURE_STORAGE_ACCOUNT_URL=https://%s.blob.core.windows.net\n' "$ST"
  printf '  AZURE_STORAGE_QUEUE_URL=https://%s.queue.core.windows.net\n' "$ST"
  if found identity show -n "$ID" -g "$RG"; then
    printf '  AZURE_CLIENT_ID=%s\n' "$(azv identity show -n "$ID" -g "$RG" --query clientId -o tsv)"
  fi
  if found cosmosdb show -n "$COSMOS" -g "$RG"; then
    printf '  Cosmos DB data-plane role assignments:\n'
    az cosmosdb sql role assignment list -a "$COSMOS" -g "$RG" \
      --query "[].{principal: principalId, role: roleDefinitionId, scope: scope}" -o table | sed 's/^/    /'
  fi
  if found keyvault show -n "$KV"; then
    printf '  Key Vault secrets (names only): https://%s.vault.azure.net/secrets\n' "$KV"
    az keyvault secret list --vault-name "$KV" --query "[].name" -o tsv | sed 's/^/    /'
  fi
}

# ── Main ────────────────────────────────────────────────────────────
ALL_STEPS=(providers storage eventgrid cosmos keyvault identity environment api indexer summary)
STEPS=("$@")
((${#STEPS[@]})) || STEPS=("${ALL_STEPS[@]}")
for step in "${STEPS[@]}"; do
  declare -F "step_${step//-/_}" >/dev/null ||
    die "unknown step '$step' (steps: ${ALL_STEPS[*]} check-eventgrid check-api)"
done

SUBSCRIPTION=$(azv account show --query name -o tsv) || die "not signed in: run az login"
printf 'Subscription: %s\nResource group: %s (%s)\n' "$SUBSCRIPTION" "$RG" "$LOC"
for step in "${STEPS[@]}"; do
  "step_${step//-/_}"
done
