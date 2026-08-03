#!/usr/bin/env bash
# Start ngrok tunnel to the local Spatial GPT Vite UI (default :5173).
# Requires: npm run dev + uvicorn already running. Does not modify the app.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

TOKEN="${NGROK_AUTHTOKEN:-}"
URL="${NGROK_URL:-}"
PORT="${NGROK_PORT:-5173}"

if [[ -z "$TOKEN" ]]; then
  echo "Set NGROK_AUTHTOKEN in .env first." >&2
  exit 1
fi

if ! command -v ngrok >/dev/null 2>&1; then
  echo "ngrok is not installed. Install via apt (see ngrok docs) then re-run." >&2
  exit 1
fi

ngrok config add-authtoken "$TOKEN" >/dev/null

if [[ -n "$URL" ]]; then
  echo "Tunneling https://${URL} → http://127.0.0.1:${PORT}"
  exec ngrok http --url="$URL" "$PORT"
else
  echo "Tunneling random ngrok URL → http://127.0.0.1:${PORT}"
  exec ngrok http "$PORT"
fi
