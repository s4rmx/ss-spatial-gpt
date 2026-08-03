#!/usr/bin/env bash
# Build two independent SLAM maps, localize scan A in scan B, align with Sim(3).
# See also: align_independent_maps.sh (visual place-matching fallback).
#
# Usage:
#   ./align_scans_via_localization.sh [--output-dir PATH] \
#     <source_images> <target_images> <source_name> <target_name>
#
# Scan B (run2) is the reference frame. Scan A is transformed into it.
#
# Output root (default: <repo>/dataset/site_runs):
#   OUTPUT_ROOT or KODIFLY_OUTPUT_DIR env, or --output-dir PATH

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$SCRIPT_DIR/lib.sh"

kodifly_parse_output_dir "$@" || exit 1
set -- "${KODIFLY_REMAINING[@]}"
kodifly_init_paths

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 [--output-dir PATH] <source_images> <target_images> <source_name> <target_name>" >&2
  exit 1
fi

SOURCE_IMAGES="$(realpath "$1")"
TARGET_IMAGES="$(realpath "$2")"
SOURCE_NAME="$3"
TARGET_NAME="$4"

OUT="$OUTPUT_ROOT"
SLAM="$KODIFLY/scripts/run_and_export_slam.sh"
LOCALIZE="$KODIFLY/scripts/localize_in_map.sh"
ALIGN="$PIPELINE/align_via_localization.py"
EXPORT_FINAL="$PIPELINE/export_final_results.py"

LOC_DIR="$OUT/${SOURCE_NAME}_in_${TARGET_NAME}"
BENCH="$PIPELINE/bench_utils.py"
FRAME_SKIP="${FRAME_SKIP:-1}"
BENCHMARK_JSON="${BENCHMARK_JSON:-$OUT/benchmark_${SOURCE_NAME}_to_${TARGET_NAME}.json}"

# open3d / scipy live in stella-tools image — mount both scan inputs + output root.
STELLA_PY_MOUNTS="$(dirname "$SOURCE_IMAGES") $(dirname "$TARGET_IMAGES") $OUT ${STELLA_PY_MOUNTS:-}"
export STELLA_PY_MOUNTS

_bench_stage() {
  local stage="$1"
  shift
  local t0 t1
  t0=$(date +%s.%N)
  "$@"
  t1=$(date +%s.%N)
  if [[ -f "$BENCH" ]]; then
    kodifly_python "$BENCH" record-stage --json "$BENCHMARK_JSON" --stage "$stage" --start "$t0" --end "$t1"
  fi
}

echo "Output root: $OUT"
echo "STELLA_TOOLS_IMAGE=${STELLA_TOOLS_IMAGE:-vpa-pipeline-stella-tools:latest}"

if [[ -f "$BENCH" ]]; then
  kodifly_python "$BENCH" init \
    --json "$BENCHMARK_JSON" \
    --backend regular \
    --source-name "$SOURCE_NAME" \
    --target-name "$TARGET_NAME" \
    --source-input "$SOURCE_IMAGES" \
    --target-input "$TARGET_IMAGES" \
    --frame-skip "$FRAME_SKIP" \
    --output-dir "$OUT"
fi

echo "=== Step 1/5: Build independent map for ${SOURCE_NAME} (source) ==="
BENCHMARK_JSON="$BENCHMARK_JSON" _bench_stage "slam_${SOURCE_NAME}" \
  env OUTPUT_ROOT="$OUT" BENCHMARK_JSON="$BENCHMARK_JSON" STELLA_PY_MOUNTS="$STELLA_PY_MOUNTS" "$SLAM" "$SOURCE_NAME" "$SOURCE_IMAGES"

echo "=== Step 2/5: Build independent map for ${TARGET_NAME} (reference) ==="
BENCHMARK_JSON="$BENCHMARK_JSON" _bench_stage "slam_${TARGET_NAME}" \
  env OUTPUT_ROOT="$OUT" START_TIMESTAMP=1000000.0 BENCHMARK_JSON="$BENCHMARK_JSON" STELLA_PY_MOUNTS="$STELLA_PY_MOUNTS" \
  "$SLAM" "$TARGET_NAME" "$TARGET_IMAGES"

echo "=== Step 3/5: Localize ${SOURCE_NAME} images in ${TARGET_NAME} map ==="
_bench_stage "localization" "$LOCALIZE" "$SOURCE_IMAGES" "$OUT/$TARGET_NAME" "$LOC_DIR"

echo "=== Step 4/5: Top-K localized poses -> Sim(3) ==="
_bench_stage "alignment" kodifly_python "$ALIGN" \
  --source-dir "$OUT/$SOURCE_NAME" \
  --target-dir "$OUT/$TARGET_NAME" \
  --localization-dir "$LOC_DIR" \
  --max-residual-m "${MAX_RESIDUAL_M:-0.5}" \
  --top-k "${TOP_K:-0}" \
  --output-json "$OUT/${SOURCE_NAME}_to_${TARGET_NAME}_sim3.json" \
  --output-csv "$OUT/${SOURCE_NAME}_to_${TARGET_NAME}_localization_pairs.csv" \
  --aligned-pcd "$OUT/${SOURCE_NAME}_aligned_to_${TARGET_NAME}.ply"

FINAL_EXPORT_DIR="${FINAL_EXPORT_DIR:-$OUT/${SOURCE_NAME}_final}"
# Final export may write outside OUT when FINAL_EXPORT_DIR is set explicitly.
STELLA_PY_MOUNTS="$STELLA_PY_MOUNTS $(dirname "$FINAL_EXPORT_DIR")"
export STELLA_PY_MOUNTS
echo "=== Step 5/5: Final export bundle ==="
_bench_stage "final_export" kodifly_python "$EXPORT_FINAL" \
  --export-dir "$FINAL_EXPORT_DIR" \
  --small-run-dir "$OUT/$SOURCE_NAME" \
  --large-run-dir "$OUT/$TARGET_NAME" \
  --sim3-json "$OUT/${SOURCE_NAME}_to_${TARGET_NAME}_sim3.json" \
  --small-images "$SOURCE_IMAGES" \
  --large-images "$TARGET_IMAGES" \
  --max-distance-m "${CORR_MAX_DISTANCE_M:-0.35}" \
  --frame-skip "$FRAME_SKIP"

if [[ -f "$BENCH" ]]; then
  kodifly_python "$BENCH" finalize --json "$BENCHMARK_JSON"
  echo "  Benchmark:    $BENCHMARK_JSON"
fi

echo ""
echo "Done."
echo "  Output root:  $OUT"
echo "  Localization: $LOC_DIR/localized_frame_trajectory.tum"
echo "  Transform:    $OUT/${SOURCE_NAME}_to_${TARGET_NAME}_sim3.json"
echo "  Aligned PCD:  $OUT/${SOURCE_NAME}_aligned_to_${TARGET_NAME}.ply"
echo "  Final export: $FINAL_EXPORT_DIR"
