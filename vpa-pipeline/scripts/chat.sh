#!/usr/bin/env bash
# Interactive agent chat for a finished (or matching-ready) run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN_ID="${1:?Usage: chat.sh <run_id>}"

if [[ -f "$ROOT/.env" ]]; then
  COMPOSE="docker compose --env-file $ROOT/.env"
else
  COMPOSE="docker compose --env-file $ROOT/.env.example"
fi

exec $COMPOSE run --rm -it \
  -e VPA_OUTPUT_ROOT="/data/runs/$RUN_ID" \
  -e STELLA_EXPORT="/data/runs/$RUN_ID/stella/scan1_final" \
  -e VPA_MATCHING_UTILS="/opt/matching" \
  api \
  --output-root "/data/runs/$RUN_ID" --site-root "/data/runs/$RUN_ID" chat

