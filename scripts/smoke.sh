#!/usr/bin/env bash
# End-to-end smoke test of a running TaxLens stack, same steps as scripts/smoke.ps1:
# ready -> user -> token -> /ask -> /ingest -> indexed -> /review. Exits non-zero on any failure.
#
#   docker compose up -d --build && scripts/smoke.sh          # the compose stack
#   SMOKE_LOCAL=1 scripts/smoke.sh                            # local uvicorn + worker
#
# With SMOKE_TOKEN set it checks a deployed revision instead (CI's smoke job), and writes nothing:
# ready (up to READY_TIMEOUT s, the cold start) -> /health -> /ask with that token, which needs only
# the ask scope (scripts/issue_token.py, docs/runbook.md § 3.2).
#
#   API_URL=https://<api fqdn> SMOKE_TOKEN=... scripts/smoke.sh
#
# Needs curl and python3 (JSON parsing). /ask and /review need an LLM key; indexing needs Pinecone.
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
PDF="${PDF:-$(dirname "$0")/../tests/fixtures/sample_tds_certificate.pdf}"
TIMEOUT="${TIMEOUT:-300}"
READY_TIMEOUT="${READY_TIMEOUT:-180}"
START=$(date +%s)

PY="${PYTHON:-}"   # the first interpreter that runs (Windows has a python3 Store stub)
if [[ -z "$PY" ]]; then
  for candidate in python3 python; do
    if "$candidate" -c "" >/dev/null 2>&1; then PY=$candidate; break; fi
  done
fi
[[ -n "$PY" ]] || { echo "FAILED: python3 or python is needed to read JSON" >&2; exit 1; }

step() { printf '[%4ss] ok  %s\n' "$(($(date +%s) - START))" "$1"; }
fail() { printf 'FAILED: %s\n' "$1" >&2; exit 1; }
json() { "$PY" -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

# call METHOD PATH [JSON]: prints the body, fails on a non-2xx status
call() {
  local out
  out=$(curl -sS --max-time 120 -w '\n%{http_code}' -X "$1" "$API_URL$2" \
    -H "Authorization: Bearer $TOKEN" ${WORKSPACE_ID:+-H "X-Workspace-Id: $WORKSPACE_ID"} \
    ${3:+-H "Content-Type: application/json" -d "$3"}) || fail "$1 $2: request failed"
  local code=${out##*$'\n'}
  [[ $code == 2* ]] || fail "$1 $2 -> HTTP $code ${out%$'\n'*}"
  printf '%s' "${out%$'\n'*}"
}

# 1) ready: a scaled-to-zero app takes a while to start, so keep asking until READY_TIMEOUT
READY_DEADLINE=$(($(date +%s) + READY_TIMEOUT))
until READY=$(curl -sS --fail-with-body --max-time 30 "$API_URL/ready" 2>&1); do
  (($(date +%s) < READY_DEADLINE)) || fail "$API_URL/ready not ready within ${READY_TIMEOUT}s: $READY"
  sleep 5
done
step "GET /ready"

if [[ -n "${SMOKE_TOKEN:-}" ]]; then
  # a deployed revision: probes plus one authenticated /ask (public corpus), nothing written
  [[ $(curl -fsS --max-time 30 "$API_URL/health" | json 'd["status"]') == ok ]] \
    || fail "GET /health did not say ok"
  step "GET /health"
  TOKEN=$SMOKE_TOKEN
  WORKSPACE_ID=""
  ANSWER=$(call POST /ask '{"question": "What is the TDS rate on rent under section 194I?"}')
  [[ -n $(printf '%s' "$ANSWER" | json 'd["answer"]') ]] || fail "/ask returned no answer"
  step "POST /ask (route $(printf '%s' "$ANSWER" | json 'd["route"]'))"
  echo "SMOKE PASSED in $(($(date +%s) - START)) s"
  exit 0
fi

# 2) user + workspace, password through stdin
STAMP=$(date +%Y%m%d%H%M%S)
EMAIL="smoke-$STAMP@example.com"
PASSWORD=$("$PY" -c "import secrets; print(secrets.token_urlsafe(24))")
ARGS=(-m scripts.create_user --email "$EMAIL" --workspace "Smoke $STAMP" --password-stdin)
if [[ -n "${SMOKE_LOCAL:-}" ]]; then
  OUTPUT=$(printf '%s\n' "$PASSWORD" | uv run python "${ARGS[@]}" 2>&1) || fail "create_user: $OUTPUT"
else
  OUTPUT=$(printf '%s\n' "$PASSWORD" | docker compose exec -T api python "${ARGS[@]}" 2>&1) \
    || fail "create_user: $OUTPUT"
fi
WORKSPACE_ID=$(printf '%s\n' "$OUTPUT" | sed -nE 's/^created workspace .*\(([0-9a-f-]{36})\)$/\1/p' | head -1)
[[ -n "$WORKSPACE_ID" ]] || fail "create_user did not report the new workspace: $OUTPUT"
step "created $EMAIL in workspace $WORKSPACE_ID"

# 3) token
TOKEN=$(curl -fsS -X POST "$API_URL/auth/token" --data-urlencode "username=$EMAIL" \
  --data-urlencode "password=$PASSWORD" | json 'd["access_token"]') || fail "POST /auth/token"
step "POST /auth/token"

# 4) ask
ANSWER=$(call POST /ask '{"question": "What is the TDS rate on rent under section 194I?"}')
[[ -n $(printf '%s' "$ANSWER" | json 'd["answer"]') ]] || fail "/ask returned no answer"
step "POST /ask (route $(printf '%s' "$ANSWER" | json 'd["route"]'))"

# 5) ingest the fixture
[[ -f "$PDF" ]] || fail "fixture not found: $PDF"
OUT=$(curl -sS -w '\n%{http_code}' -X POST "$API_URL/ingest" \
  -H "Authorization: Bearer $TOKEN" -H "X-Workspace-Id: $WORKSPACE_ID" \
  -F "file=@$PDF;type=application/pdf" -F "doc_type=client_doc")
[[ ${OUT##*$'\n'} == 202 ]] || fail "POST /ingest -> HTTP ${OUT##*$'\n'} ${OUT%$'\n'*}"
DOC_ID=$(printf '%s' "${OUT%$'\n'*}" | json 'd["document_id"]')
step "POST /ingest -> document $DOC_ID"

# 6) wait for the worker
DEADLINE=$(($(date +%s) + TIMEOUT))
while :; do
  STATUS=$(call GET "/documents/$DOC_ID" | json 'd["status"]')
  [[ $STATUS == indexed ]] && break
  [[ $STATUS == failed || $STATUS == needs_ocr ]] && fail "indexing ended as $STATUS"
  (($(date +%s) < DEADLINE)) || fail "still '$STATUS' after ${TIMEOUT}s: is the worker running?"
  sleep 3
done
step "indexed"

# 7) review
REVIEW=$(call POST /review "{\"document_id\": \"$DOC_ID\"}")
[[ -n $(printf '%s' "$REVIEW" | json 'd["summary"]') ]] || fail "/review returned no summary"
step "POST /review ($(printf '%s' "$REVIEW" | json 'len(d["findings"])') finding(s))"

echo "SMOKE PASSED in $(($(date +%s) - START)) s"
