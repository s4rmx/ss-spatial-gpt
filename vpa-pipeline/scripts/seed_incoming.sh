#!/usr/bin/env bash
# Copy scan videos into data/incoming/{run_id}/ under vpa-pipeline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:?Usage: seed_incoming.sh <run_id> [scan1_path] [scan2_path]}"
SCAN1="${2:-$ROOT/../two_scan_site/scan1.MP4}"
SCAN2="${3:-$ROOT/../two_scan_site/scan2.MP4}"
DEST="$ROOT/data/incoming/$RUN_ID"
mkdir -p "$DEST"

cp -n "$ROOT/data/incoming/_example/meta.json" "$DEST/meta.json" 2>/dev/null || true
# overwrite meta run_id
python3 - <<PY
import json
from pathlib import Path
p = Path("$DEST/meta.json")
data = json.loads(p.read_text()) if p.exists() else {}
data["run_id"] = "$RUN_ID"
p.write_text(json.dumps(data, indent=2) + "\n")
PY

cp -f "$SCAN1" "$DEST/scan1.mp4"
cp -f "$SCAN2" "$DEST/scan2.mp4"
echo "Seeded $DEST"
ls -lh "$DEST"
echo "Next: ./scripts/run_e2e.sh $RUN_ID"
