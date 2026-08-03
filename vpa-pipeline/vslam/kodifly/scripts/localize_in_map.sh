#!/usr/bin/env bash
# Localize images from one scan inside another scan's map (stella --disable-mapping).
#
# Usage:
#   ./localize_in_map.sh <source_images> <target_map_dir> <output_dir>
#
# Example (localize run1 frames in run2 map):
#   ./localize_in_map.sh \
#     /path/to/run1 \
#     "$OUTPUT_ROOT/run2" \
#     "$OUTPUT_ROOT/run1_in_run2"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$SCRIPT_DIR/lib.sh"
kodifly_init_paths

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <source_images> <target_map_dir> <output_dir>" >&2
  exit 1
fi

SOURCE_IMAGES="$(realpath "$1")"
TARGET_MAP_DIR="$(realpath "$2")"
OUTPUT_DIR="$(realpath "$3")"
CAMERA_YAML="${CAMERA_YAML:-$PIPELINE/camera_dense.yaml}"
VOCAB_DIR="$TOPDIR/vocab"
IMAGE="${STELLA_DOCKER_IMAGE:-stella_vslam-iridescence:latest}"
LOG_LEVEL="${LOG_LEVEL:-info}"
FRAME_SKIP="${FRAME_SKIP:-1}"
START_TIMESTAMP="${START_TIMESTAMP:-0.0}"

if [[ -d "$SOURCE_IMAGES" ]]; then
  INPUT_KIND="images"
  SLAM_BIN="run_image_slam"
  SLAM_INPUT_FLAG="-d /input/frames"
  INPUT_MOUNT=(-v "$SOURCE_IMAGES:/input/frames:ro")
elif [[ -f "$SOURCE_IMAGES" ]]; then
  INPUT_KIND="video"
  INPUT_DIR="$(dirname "$SOURCE_IMAGES")"
  INPUT_NAME="$(basename "$SOURCE_IMAGES")"
  SLAM_BIN="run_video_slam"
  SLAM_INPUT_FLAG="-m /input/$INPUT_NAME"
  INPUT_MOUNT=(-v "$INPUT_DIR:/input:ro")
else
  echo "Source images or video not found: $SOURCE_IMAGES" >&2
  exit 1
fi
if [[ ! -f "$TARGET_MAP_DIR/map.msg" ]]; then
  echo "Target map not found: $TARGET_MAP_DIR/map.msg" >&2
  exit 1
fi
if [[ ! -f "$CAMERA_YAML" ]]; then
  echo "Camera config not found: $CAMERA_YAML" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
cp "$CAMERA_YAML" "$OUTPUT_DIR/camera.yaml"

echo "=== Localize source images in target map ==="
echo "Source: $SOURCE_IMAGES ($INPUT_KIND)"
echo "Target map:    $TARGET_MAP_DIR/map.msg"
echo "Output:        $OUTPUT_DIR"

docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  "${INPUT_MOUNT[@]}" \
  -v "$VOCAB_DIR:/vocab:ro" \
  -v "$TARGET_MAP_DIR:/target_map:ro" \
  -v "$OUTPUT_DIR:/output" \
  "$IMAGE" \
  -c "cd /stella_vslam_examples/build && ./$SLAM_BIN \
    -v /vocab/orb_vocab.fbow \
    $SLAM_INPUT_FLAG \
    -c /output/camera.yaml \
    --frame-skip $FRAME_SKIP \
    --no-sleep \
    --auto-term \
    --viewer none \
    --log-level $LOG_LEVEL \
    --disable-mapping \
    --map-db-in /target_map/map.msg \
    -t $START_TIMESTAMP \
    --eval-log-dir /output \
    > /output/localization.log 2>&1"

if [[ -f "$OUTPUT_DIR/frame_trajectory.txt" ]]; then
  mv -f "$OUTPUT_DIR/frame_trajectory.txt" "$OUTPUT_DIR/localized_frame_trajectory.tum"
fi
if [[ -f "$OUTPUT_DIR/keyframe_trajectory.txt" ]]; then
  mv -f "$OUTPUT_DIR/keyframe_trajectory.txt" "$OUTPUT_DIR/localized_keyframe_trajectory.tum"
fi

echo "Done: $OUTPUT_DIR/localized_frame_trajectory.tum"
