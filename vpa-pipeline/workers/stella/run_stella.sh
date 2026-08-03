#!/usr/bin/env bash
# Zone A: run Stella align into data/runs/{run_id}/stella/
# Uses in-tree vslam/ under vpa-pipeline (not two_scan_site).
set -euo pipefail

RUN_DIR="${1:?Usage: run_stella.sh /path/to/data/runs/RUN_ID}"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
INPUTS="$RUN_DIR/inputs"
STELLA_OUT="$RUN_DIR/stella"
FINAL_EXPORT="$STELLA_OUT/scan1_final"
META="$INPUTS/meta.json"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# workers/stella -> vpa-pipeline root
PIPELINE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VSLAM="${VSLAM_ROOT:-$PIPELINE_ROOT/vslam}"
ALIGN_SCRIPT="$VSLAM/kodifly/scripts/align_scans_via_localization.sh"

if [[ ! -f "$ALIGN_SCRIPT" ]]; then
  echo "ERROR: align script not found: $ALIGN_SCRIPT" >&2
  echo "Expected vendored Stella at $PIPELINE_ROOT/vslam" >&2
  exit 1
fi

find_video() {
  local which="$1"
  for ext in mp4 MP4 mov MOV; do
    if [[ -f "$INPUTS/scan${which}.${ext}" ]]; then
      echo "$INPUTS/scan${which}.${ext}"
      return 0
    fi
  done
  return 1
}

SCAN1="$(find_video 1)" || { echo "ERROR: missing scan1 video in $INPUTS" >&2; exit 1; }
SCAN2="$(find_video 2)" || { echo "ERROR: missing scan2 video in $INPUTS" >&2; exit 1; }

FRAME_SKIP="${FRAME_SKIP:-15}"
if [[ -f "$META" ]] && command -v python3 >/dev/null 2>&1; then
  FS="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('frame_skip',''))" "$META" 2>/dev/null || true)"
  if [[ -n "$FS" ]]; then
    FRAME_SKIP="$FS"
  fi
fi

mkdir -p "$STELLA_OUT"

if [[ -f "$FINAL_EXPORT/manifest.json" && "${FORCE_STELLA:-0}" != "1" ]]; then
  echo "Stella export already exists at $FINAL_EXPORT (set FORCE_STELLA=1 to redo)"
  exit 0
fi

export OUTPUT_ROOT="$STELLA_OUT"
export FINAL_EXPORT_DIR="$FINAL_EXPORT"
export FRAME_SKIP
export BENCHMARK_JSON="$STELLA_OUT/benchmark_scan1_to_scan2.json"
export STELLA_DOCKER_IMAGE="${STELLA_DOCKER_IMAGE:-stella_vslam-iridescence:latest}"

echo "=== Stella Zone A ==="
echo "VSLAM=$VSLAM"
echo "SCAN1=$SCAN1"
echo "SCAN2=$SCAN2"
echo "OUTPUT_ROOT=$OUTPUT_ROOT"
echo "FRAME_SKIP=$FRAME_SKIP"
echo "IMAGE=$STELLA_DOCKER_IMAGE"

cd "$VSLAM"
bash "$ALIGN_SCRIPT" "$SCAN1" "$SCAN2" scan1 scan2

if [[ ! -f "$FINAL_EXPORT/manifest.json" ]]; then
  echo "ERROR: Stella finished but manifest missing: $FINAL_EXPORT/manifest.json" >&2
  exit 1
fi

echo "Stella complete: $FINAL_EXPORT"
