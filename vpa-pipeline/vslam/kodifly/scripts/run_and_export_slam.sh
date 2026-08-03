#!/usr/bin/env bash
# Run stella_vslam on a video or image directory and export camera poses + point cloud.
#
# Usage:
#   ./run_and_export_slam.sh [--output-dir PATH] <run_name> <video_or_image_dir> [camera_yaml]
#
# Examples:
#   ./run_and_export_slam.sh run1 /home/kodifly/Downloads/office-runs/run1
#   OUTPUT_ROOT=/data/vpa ./run_and_export_slam.sh run2 "/path/to/run 2"
#
# Outputs (under $OUTPUT_ROOT/<run_name>/):
#   map.msg, frame_trajectory.tum, keyframe_trajectory.tum,
#   pointcloud.ply, pointcloud.pcd, camera_poses.ply, slam.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$SCRIPT_DIR/lib.sh"

kodifly_parse_output_dir "$@" || exit 1
set -- "${KODIFLY_REMAINING[@]}"
kodifly_init_paths

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 [--output-dir PATH] <run_name> <video_or_image_dir> [camera_yaml]" >&2
  exit 1
fi

RUN_NAME="$1"
INPUT_PATH="$(realpath "$2")"
CAMERA_YAML="${3:-$PIPELINE/camera_dense.yaml}"
OUTPUT_DIR="$OUTPUT_ROOT/$RUN_NAME"
VOCAB_DIR="$TOPDIR/vocab"
EXPORT_SCRIPT="$PIPELINE/export_map.py"
SPHERES_SCRIPT="$PIPELINE/export_camera_spheres.py"
BENCH="$PIPELINE/bench_utils.py"
IMAGE="${STELLA_DOCKER_IMAGE:-stella_vslam-iridescence:latest}"
FRAME_SKIP="${FRAME_SKIP:-1}"
START_TIMESTAMP="${START_TIMESTAMP:-0.0}"

if [[ ! -e "$INPUT_PATH" ]]; then
  echo "Input not found: $INPUT_PATH" >&2
  exit 1
fi
if [[ ! -f "$CAMERA_YAML" ]]; then
  echo "Camera config not found: $CAMERA_YAML" >&2
  exit 1
fi
if [[ ! -f "$VOCAB_DIR/orb_vocab.fbow" ]]; then
  echo "ORB vocabulary not found: $VOCAB_DIR/orb_vocab.fbow" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
cp "$CAMERA_YAML" "$OUTPUT_DIR/camera.yaml"
rm -f "$OUTPUT_DIR/slam.log"

if [[ -d "$INPUT_PATH" ]]; then
  INPUT_KIND="images"
  SLAM_BIN="run_image_slam"
  SLAM_INPUT_FLAG="-d /input/frames"
  INPUT_MOUNT=(-v "$INPUT_PATH:/input/frames:ro")
else
  INPUT_KIND="video"
  INPUT_DIR="$(dirname "$INPUT_PATH")"
  INPUT_NAME="$(basename "$INPUT_PATH")"
  SLAM_BIN="run_video_slam"
  SLAM_INPUT_FLAG="-m /input/$INPUT_NAME"
  INPUT_MOUNT=(-v "$INPUT_DIR:/input:ro")
fi

echo "=== SLAM run: $RUN_NAME ==="
echo "Input:  $INPUT_PATH ($INPUT_KIND)"
echo "Config: $CAMERA_YAML"
echo "Output: $OUTPUT_DIR (root: $OUTPUT_ROOT)"

# Python exports need open3d — run in stella-tools image (not host pip).
# Mount input parent so --image-source absolute paths resolve inside the container.
STELLA_PY_MOUNTS="$(dirname "$INPUT_PATH") $(dirname "$OUTPUT_DIR") ${STELLA_PY_MOUNTS:-}"
export STELLA_PY_MOUNTS

if [[ -n "${BENCHMARK_JSON:-}" && -f "$BENCH" ]]; then
  kodifly_python "$BENCH" record-run-input \
    --json "$BENCHMARK_JSON" \
    --run-name "$RUN_NAME" \
    --input "$INPUT_PATH" \
    --frame-skip "$FRAME_SKIP"
fi

SLAM_T0=$(date +%s.%N)
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  "${INPUT_MOUNT[@]}" \
  -v "$VOCAB_DIR:/vocab:ro" \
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
    --log-level info \
    -t $START_TIMESTAMP \
    --eval-log-dir /output \
    --map-db-out /output/map.msg > /output/slam.log 2>&1"
SLAM_T1=$(date +%s.%N)
if [[ -n "${BENCHMARK_JSON:-}" && -f "$BENCH" ]]; then
  kodifly_python "$BENCH" record-stage \
    --json "$BENCHMARK_JSON" \
    --stage "slam_${RUN_NAME}" \
    --start "$SLAM_T0" \
    --end "$SLAM_T1"
fi

if [[ -f "$OUTPUT_DIR/frame_trajectory.txt" ]]; then
  mv -f "$OUTPUT_DIR/frame_trajectory.txt" "$OUTPUT_DIR/frame_trajectory.tum"
fi
if [[ -f "$OUTPUT_DIR/keyframe_trajectory.txt" ]]; then
  mv -f "$OUTPUT_DIR/keyframe_trajectory.txt" "$OUTPUT_DIR/keyframe_trajectory.tum"
fi

echo "=== Exporting point cloud from map.msg ==="
EXPORT_T0=$(date +%s.%N)
kodifly_python "$EXPORT_SCRIPT" "$OUTPUT_DIR/map.msg" -o "$OUTPUT_DIR" \
  --image-source "$INPUT_PATH" \
  --frame-skip "$FRAME_SKIP" \
  --start-timestamp "$START_TIMESTAMP"
EXPORT_T1=$(date +%s.%N)
if [[ -n "${BENCHMARK_JSON:-}" && -f "$BENCH" ]]; then
  kodifly_python "$BENCH" record-stage \
    --json "$BENCHMARK_JSON" \
    --stage "export_${RUN_NAME}" \
    --start "$EXPORT_T0" \
    --end "$EXPORT_T1"
fi

if [[ -f "$OUTPUT_DIR/landmarks.ply" ]]; then
  cp -f "$OUTPUT_DIR/landmarks.ply" "$OUTPUT_DIR/pointcloud.ply"
fi
if [[ -f "$OUTPUT_DIR/landmarks.pcd" ]]; then
  cp -f "$OUTPUT_DIR/landmarks.pcd" "$OUTPUT_DIR/pointcloud.pcd"
fi
if [[ -f "$OUTPUT_DIR/keyframes.ply" ]]; then
  cp -f "$OUTPUT_DIR/keyframes.ply" "$OUTPUT_DIR/camera_poses.ply"
fi

if [[ -f "$SPHERES_SCRIPT" ]]; then
  if [[ -f "$OUTPUT_DIR/frame_trajectory.tum" ]]; then
    kodifly_python "$SPHERES_SCRIPT" \
      --tum "$OUTPUT_DIR/frame_trajectory.tum" \
      -o "$OUTPUT_DIR/camera_frames_spheres.ply"
  fi
  if [[ -f "$OUTPUT_DIR/keyframes.tum" ]]; then
    kodifly_python "$SPHERES_SCRIPT" \
      --tum "$OUTPUT_DIR/keyframes.tum" \
      -o "$OUTPUT_DIR/camera_keyframes_spheres.ply" \
      --no-viewer-frame
  fi
fi

echo ""
echo "Done. Saved to $OUTPUT_DIR:"
ls -lh "$OUTPUT_DIR"/*.{tum,ply,pcd,msg} 2>/dev/null || ls -lh "$OUTPUT_DIR"
