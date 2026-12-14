#!/usr/bin/env bash
# Measures an image under the limits its Container Apps run with (1 CPU, 2 GiB: infra/deploy.sh):
# the cold start of the API, and whether the indexer's models fit and how fast they embed.
#
#   scripts/measure_image.sh taxlens:ci            # markdown table rows on stdout
#   RUNS=5 scripts/measure_image.sh ghcr.io/sam15b/taxlens:latest
#
# Not measured here: pulling the image, which on a node that doesn't have it comes on top.
set -euo pipefail

IMAGE=${1:?usage: scripts/measure_image.sh <image>}
RUNS=${RUNS:-3}
PORT=${PORT:-8099}
LIMITS=(--cpus 1 --memory 2g --memory-swap 2g)
NAME=taxlens-measure-$$

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

now() { date +%s%3N; }
median() { sort -n | awk '{v[NR]=$1} END {print v[int((NR+1)/2)]}'; }

# Seconds until a request to $1 returns a body matching $2.
wait_for() {
  local start=$3
  for _ in $(seq 1 600); do
    if curl -s --max-time 30 "http://localhost:$PORT$1" | grep -q "$2"; then
      awk -v ms=$(($(now) - start)) 'BEGIN {printf "%.1f\n", ms/1000}'
      return 0
    fi
    sleep 0.2
  done
  docker logs "$NAME" >&2
  return 1
}

health=() ready=()
for _ in $(seq 1 "$RUNS"); do
  cleanup
  start=$(now)
  docker run -d --name "$NAME" "${LIMITS[@]}" -p "$PORT:8000" \
    -e PHOENIX_COLLECTOR_ENDPOINT= -e EMBEDDING_THREADS=1 "$IMAGE" >/dev/null
  health+=("$(wait_for /health '"ok"' "$start")")
  # The other checks need Azure and Pinecone; "models" is what the start has to load.
  ready+=("$(wait_for /ready '"models":"ok"' "$start")")
done
memory=$(docker stats --no-stream --format '{{.MemUsage}}' "$NAME" | cut -d/ -f1)
cleanup

echo "| docker run to first \`/health\` (median of $RUNS) | $(printf '%s\n' "${health[@]}" | median) s |"
echo "| docker run to models loaded in \`/ready\` (median of $RUNS) | $(printf '%s\n' "${ready[@]}" | median) s |"
echo "| API memory once warm | $memory |"

# The indexer on full-size chunks (512 tokens), everything it loads included. Exit 137 = OOM-killed.
docker run --rm --name "$NAME" "${LIMITS[@]}" -e PHOENIX_COLLECTOR_ENDPOINT= \
  -e EMBEDDING_THREADS=1 "$IMAGE" python -c '
import resource, time
import taxlens.worker.indexer
from taxlens.llm.embeddings import embed_sparse, embed_texts
from taxlens.security.pii import get_masker

chunks = ["Section 194J: fees for professional services, tax deducted at source. " * 40] * 16
get_masker().mask(chunks[0])
embed_texts(chunks[:1]), embed_sparse(["load"])
started = time.perf_counter()
embed_texts(chunks), embed_sparse(chunks)
per_chunk = (time.perf_counter() - started) / len(chunks)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"| indexer: embedding one 512-token chunk | {per_chunk:.2f} s |")
print(f"| indexer: peak memory (limit 2 GiB) | {peak:.2f} GB |")
' || { code=$?; echo "| indexer: 16 chunks | failed, exit $code |"; exit "$code"; }
