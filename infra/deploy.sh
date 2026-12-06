#!/usr/bin/env bash
# TaxLens Azure provisioning (docs/08-deployment-cicd.md § 8.1–8.2). Run it in Git Bash or WSL
# after `az login`:
#
#   infra/deploy.sh                 every step below, in order
#   infra/deploy.sh storage         only the steps named
#
# Steps: providers storage summary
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

# ── Steps ───────────────────────────────────────────────────────────
step_providers() {
  log "Resource providers and resource group $RG"
  local ns
  for ns in Microsoft.Storage Microsoft.EventGrid Microsoft.DocumentDB Microsoft.KeyVault \
    Microsoft.ManagedIdentity; do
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

step_summary() {
  log "Resources in $RG"
  az resource list -g "$RG" -o table
  printf '\nFor the Container Apps (day 20):\n'
  printf '  AZURE_STORAGE_ACCOUNT_URL=https://%s.blob.core.windows.net\n' "$ST"
  printf '  AZURE_STORAGE_QUEUE_URL=https://%s.queue.core.windows.net\n' "$ST"
}

# ── Main ────────────────────────────────────────────────────────────
ALL_STEPS=(providers storage summary)
STEPS=("$@")
((${#STEPS[@]})) || STEPS=("${ALL_STEPS[@]}")
for step in "${STEPS[@]}"; do
  declare -F "step_${step//-/_}" >/dev/null || die "unknown step '$step' (steps: ${ALL_STEPS[*]})"
done

SUBSCRIPTION=$(azv account show --query name -o tsv) || die "not signed in: run az login"
printf 'Subscription: %s\nResource group: %s (%s)\n' "$SUBSCRIPTION" "$RG" "$LOC"
for step in "${STEPS[@]}"; do
  "step_${step//-/_}"
done
