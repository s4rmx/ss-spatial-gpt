#!/usr/bin/env bash
# Bootstrap a demo run from existing two_scan_site/outputs-no-dtw (skip Stella+matching)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:-demo}"
SRC="${2:-$ROOT/../two_scan_site/outputs-no-dtw}"
DEST="$ROOT/data/runs/$RUN_ID"

if [[ ! -d "$SRC" ]]; then
  echo "Source not found: $SRC" >&2
  exit 1
fi

mkdir -p "$DEST"
echo "Syncing $SRC -> $DEST (this may take a while) ..."
rsync -a --info=progress2 \
  --exclude 'experiments/' \
  --exclude '*.mp4' \
  "$SRC/" "$DEST/"

mkdir -p "$DEST/inputs"
if [[ ! -f "$DEST/inputs/meta.json" ]]; then
  cat > "$DEST/inputs/meta.json" <<EOF
{
  "run_id": "$RUN_ID",
  "frame_skip": 15
}
EOF
fi

export PYTHONPATH="${ROOT}/packages/common:${PYTHONPATH:-}"
python3 - <<PY
from pathlib import Path
from vpa_common.paths import RunPaths, update_stage_status
paths = RunPaths.from_run_dir(Path("${DEST}"))
for stage, state, msg in [
    ("prepare", "succeeded", "bootstrapped"),
    ("stella", "skipped", "imported from outputs-no-dtw"),
    ("matching", "skipped", "imported from outputs-no-dtw"),
    ("enrich", "pending", ""),
    ("site_report", "pending", ""),
]:
    update_stage_status(paths, stage, state, message=msg)
print(f"Demo run ready: {paths.run_dir}")
print("Next:")
print(f"  docker compose build site-report")
print(f"  docker compose run --rm -e VPA_OUTPUT_ROOT=/data/runs/${RUN_ID} site-report --output-root /data/runs/${RUN_ID} enrich")
print(f"  ./scripts/chat.sh ${RUN_ID}")
PY
