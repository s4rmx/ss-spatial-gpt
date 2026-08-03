#!/usr/bin/env bash
# Build two independent maps, then estimate Sim(3) between them using
# high-confidence overlapping views (NOT localization).
#
# Usage:
#   ./align_independent_maps.sh [--output-dir PATH] \
#     <run1_images> <run2_images> <run1_name> <run2_name>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$SCRIPT_DIR/lib.sh"

kodifly_parse_output_dir "$@" || exit 1
set -- "${KODIFLY_REMAINING[@]}"
kodifly_init_paths

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 [--output-dir PATH] <run1_images> <run2_images> <run1_name> <run2_name>" >&2
  exit 1
fi

RUN1_IMAGES="$(realpath "$1")"
RUN2_IMAGES="$(realpath "$2")"
RUN1_NAME="$3"
RUN2_NAME="$4"

OUT="$OUTPUT_ROOT"
SCRIPT="$KODIFLY/scripts/run_and_export_slam.sh"
ALIGN="$PIPELINE/align_independent_maps.py"

echo "Output root: $OUT"

echo "=== Step 1/3: Build independent map for ${RUN1_NAME} ==="
env OUTPUT_ROOT="$OUT" "$SCRIPT" "$RUN1_NAME" "$RUN1_IMAGES"

echo "=== Step 2/3: Build independent map for ${RUN2_NAME} ==="
env OUTPUT_ROOT="$OUT" FRAME_SKIP=1 START_TIMESTAMP=1000000.0 "$SCRIPT" "$RUN2_NAME" "$RUN2_IMAGES"

echo "=== Step 3/3: Find common views + estimate Sim(3) ==="
python3 "$ALIGN" \
  --run1-images "$RUN1_IMAGES" \
  --run2-images "$RUN2_IMAGES" \
  --run1-dir "$OUT/$RUN1_NAME" \
  --run2-dir "$OUT/$RUN2_NAME" \
  --output-json "$OUT/${RUN1_NAME}_to_${RUN2_NAME}_sim3.json" \
  --output-csv "$OUT/${RUN1_NAME}_to_${RUN2_NAME}_pairs.csv" \
  --aligned-pcd "$OUT/${RUN1_NAME}_aligned_to_${RUN2_NAME}.ply"

echo ""
echo "Done."
echo "  Output root: $OUT"
echo "  Transform: $OUT/${RUN1_NAME}_to_${RUN2_NAME}_sim3.json"
echo "  Pairs:     $OUT/${RUN1_NAME}_to_${RUN2_NAME}_pairs.csv"
echo "  Aligned:   $OUT/${RUN1_NAME}_aligned_to_${RUN2_NAME}.ply"
