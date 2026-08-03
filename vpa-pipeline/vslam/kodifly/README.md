# Kodifly VPA Pipeline (stella_vslam)

Two-scan visual positioning and alignment for **equirectangular / Insta360** site captures.
Builds independent SLAM maps per run, localizes one scan in the other, estimates **Sim(3)** (scale + pose), and exports a standard result bundle for CloudCompare and review.

Forked from [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam) with Kodifly-specific tooling in `kodifly/` (this directory). Upstream build scripts remain in `scripts/ubuntu/`.

---

## Overview

```
run1 images/video ──► SLAM map 1 ──┐
                                    ├──► localize run1 in map2 ──► Sim(3) ──► final export
run2 images/video ──► SLAM map 2 ──┘
```

**Reference frame:** run2 (target). Run1 (source) is transformed into run2's coordinate frame.

---

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| Linux + NVIDIA GPU | Docker runs SLAM with `--gpus all` |
| Docker + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) | See `scripts/ubuntu/install_*.sh` |
| ORB vocabulary | `vocab/orb_vocab.fbow` (via `scripts/ubuntu/download_sampledata.sh`) |
| Python 3.10+ | Host-side export / viz |
| `open3d`, `opencv-python`, `numpy`, `scipy`, `msgpack` | `pip install open3d opencv-python numpy scipy msgpack` |
| `ffmpeg` | Optional; for extracting frames from MP4 |

### Build Docker image

```bash
cd /path/to/stella_vslam
./scripts/ubuntu/build_stella_vslam_docker.sh
```

Image default: `stella_vslam-iridescence:latest` (override with `STELLA_DOCKER_IMAGE`).

---

## Quick start: full pipeline

### Inputs

- **Source (run1):** image directory or MP4 (smaller / earlier scan)
- **Target (run2):** image directory or MP4 (reference scan)
- Images should be **equirectangular 3840×1920** (edit `kodifly/pipeline/camera_dense.yaml` if different)

### One command (recommended)

```bash
cd /path/to/stella_vslam

# Default output: dataset/site_runs/
FRAME_SKIP=15 \
./kodifly/scripts/align_scans_via_localization.sh \
  /path/to/run1_images_or_video \
  /path/to/run2_images_or_video \
  my_run1 my_run2

# Custom output root (all runs + final bundle land here):
FRAME_SKIP=15 \
./kodifly/scripts/align_scans_via_localization.sh \
  --output-dir /data/site_captures/vpa_run_01 \
  /path/to/run1_images_or_video \
  /path/to/run2_images_or_video \
  my_run1 my_run2
```

This runs **5 steps**:

1. SLAM map for run1 (source)
2. SLAM map for run2 (target / reference)
3. Localize run1 frames in run2's map
4. Sim(3) alignment from high-quality pose pairs
5. **Final export bundle** → `$OUTPUT_ROOT/<source_name>_final/`

Set the output root with `OUTPUT_ROOT` / `KODIFLY_OUTPUT_DIR`, or `--output-dir PATH` on shell scripts.

### Example with Insta360 MP4s

```bash
# Extract frames once (optional; SLAM accepts MP4 via image dir or use frames for correspondence)
mkdir -p /tmp/run1_frames /tmp/run2_frames
ffmpeg -i ~/Downloads/run1.MP4 -q:v 2 /tmp/run1_frames/frame_%04d.jpg
ffmpeg -i ~/Downloads/run2.MP4 -q:v 2 /tmp/run2_frames/frame_%04d.jpg

FRAME_SKIP=15 \
./kodifly/scripts/align_scans_via_localization.sh \
  /tmp/run1_frames \
  /tmp/run2_frames \
  site_run1 site_run2
```

---

## Final export layout

All deliverables land under **`$OUTPUT_ROOT`** (default: `dataset/site_runs/`):

```
$OUTPUT_ROOT/
├── <run1>/                      # SLAM map + trajectory
├── <run2>/                      # Reference SLAM map
├── <run1>_in_<run2>/            # Localization poses
├── <run1>_to_<run2>_sim3.json   # Alignment transform
└── <run1>_final/                # Final review bundle
    ├── unaligned/
    ├── aligned/
    ├── frames_used/
    ├── correspondence/
    ├── correspondence_pairs.json
    └── manifest.json
```

Legacy shorthand: `dataset/site_runs/<source_name>_final/` when using defaults.

| Path | Contents |
|------|----------|
| `unaligned/` | Native-frame point clouds (PLY/PCD) + camera sphere meshes (purple run1, red run2) |
| `aligned/` | Run1 aligned into run2, combined overlay, reference run2, aligned camera spheres, `sim3.json` |
| `frames_used/run1/` | Images actually processed by SLAM (with `frames_index.json`) |
| `frames_used/run2/` | Same for run2 |
| `correspondence/` | Top/bottom JPG pairs (small frame over nearest large frame) |
| `correspondence_pairs.json` | Machine-readable pair index + distances |
| `manifest.json` | Export metadata |

### CloudCompare

Load from `aligned/`:

- `run1_aligned_with_run2.ply`
- `run1_cameras_aligned_spheres.ply`
- `run2_cameras_spheres.ply`

Or from `unaligned/` to inspect before alignment.

---

## Step-by-step (manual)

### 1. Single SLAM run

```bash
FRAME_SKIP=15 ./kodifly/scripts/run_and_export_slam.sh my_run1 /path/to/run1_images
```

Outputs under `$OUTPUT_ROOT/<run_name>/` (default: `dataset/site_runs/my_run1/`):

- `map.msg`, `frame_trajectory.tum`, `pointcloud.ply`
- `camera_frames_spheres.ply`, `camera_keyframes_spheres.ply`

### 2. Localize run1 in run2's map

```bash
FRAME_SKIP=15 ./kodifly/scripts/localize_in_map.sh \
  /path/to/run1_images \
  "$OUTPUT_ROOT/my_run2" \
  "$OUTPUT_ROOT/my_run1_in_my_run2"
```

### 3. Sim(3) alignment

```bash
python3 kodifly/pipeline/align_via_localization.py \
  --source-dir "$OUTPUT_ROOT/my_run1" \
  --target-dir "$OUTPUT_ROOT/my_run2" \
  --localization-dir "$OUTPUT_ROOT/my_run1_in_my_run2" \
  --output-json "$OUTPUT_ROOT/my_run1_to_my_run2_sim3.json" \
  --aligned-pcd "$OUTPUT_ROOT/my_run1_aligned_to_my_run2.ply"
```

### 4. Final export only (maps already built)

```bash
python3 kodifly/pipeline/export_final_results.py \
  --export-dir "$OUTPUT_ROOT/my_run1_final" \
  --small-run-dir "$OUTPUT_ROOT/my_run1" \
  --large-run-dir "$OUTPUT_ROOT/my_run2" \
  --sim3-json "$OUTPUT_ROOT/my_run1_to_my_run2_sim3.json" \
  --small-images /path/to/run1_images \
  --large-images /path/to/run2_images \
  --frame-skip 15 \
  --max-distance-m 0.35
```

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OUTPUT_ROOT` | `dataset/site_runs` | Root for SLAM runs, alignment files, and final export |
| `KODIFLY_OUTPUT_DIR` | (same) | Alias for `OUTPUT_ROOT` |
| `FRAME_SKIP` | `1` | Process every Nth frame (15 ≈ 2 fps from 30 fps video) |
| `STELLA_DOCKER_IMAGE` | `stella_vslam-iridescence:latest` | Docker image |
| `MAX_RESIDUAL_M` | `0.5` | Max pose residual for Sim(3) pairs (meters, SLAM units) |
| `TOP_K` | `0` | Keep top-K pairs only (`0` = all under threshold) |
| `CORR_MAX_DISTANCE_M` | `0.35` | Max aligned pose distance for correspondence matching |
| `FINAL_EXPORT_DIR` | `$OUTPUT_ROOT/<source>_final` | Override final bundle path only |
| `BENCHMARK_JSON` | auto | Timing + resolution benchmark output |

---

## Visualization

### Open3D (interactive)

```bash
# Uses OUTPUT_ROOT (default: dataset/site_runs)
python3 kodifly/pipeline/visualize_maps.py \
  --run1 my_run1 \
  --run2 my_run2

# Or pass an explicit root:
python3 kodifly/pipeline/visualize_maps.py \
  --output-root "$OUTPUT_ROOT" \
  --run1 my_run1 \
  --run2 my_run2
```

### Export camera spheres only

```bash
python3 kodifly/pipeline/export_camera_spheres.py \
  --tum dataset/site_runs/my_run1/frame_trajectory.tum \
  -o /tmp/run1_cameras.ply \
  --color 0.6 0.2 0.9
```

---

## Benchmarking

The pipeline writes `$OUTPUT_ROOT/benchmark_<run1>_to_<run2>.json` with:

- Input resolution and frame counts
- Effective frames after `FRAME_SKIP`
- Per-stage timings (SLAM, localization, alignment, export)

Probe an input without running SLAM:

```bash
python3 kodifly/pipeline/bench_utils.py probe-input /path/to/video.MP4 --frame-skip 15
```

---

## Configuration

| File | Purpose |
|------|---------|
| `kodifly/pipeline/camera_dense.yaml` | Equirectangular 3840×1920, ORB features, masking |
| `kodifly/pipeline/paths.py` | Default output root (`OUTPUT_ROOT` / `KODIFLY_OUTPUT_DIR`) |
| `kodifly/pipeline/coord_frames.py` | Viewer / export coordinate conventions |

Edit masking rectangles in `camera_dense.yaml` if feature tracking is poor (poles, tripod, dynamic regions).

---

## Repository layout

```
stella_vslam/
├── kodifly/                     # Kodifly VPA tooling (this README)
│   ├── pipeline/                # Python export, alignment, viz
│   │   ├── paths.py
│   │   ├── align_via_localization.py
│   │   ├── export_final_results.py
│   │   ├── export_map.py
│   │   ├── export_camera_spheres.py
│   │   ├── make_top_bottom_correspondences.py
│   │   ├── visualize_maps.py
│   │   ├── bench_utils.py
│   │   └── camera_dense.yaml
│   └── scripts/                 # Shell entrypoints
│       ├── lib.sh                          # OUTPUT_ROOT helpers
│       ├── align_scans_via_localization.sh   # Full pipeline
│       ├── run_and_export_slam.sh            # Single SLAM + export
│       └── localize_in_map.sh                # Localization only
├── scripts/ubuntu/              # Upstream Docker / install helpers
└── dataset/site_runs/           # Run outputs only (gitignored except .gitkeep)
```

**Do not put Python scripts or configs under `dataset/`** — all Kodifly code belongs in `kodifly/`.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| SLAM hangs after init | Ensure `--auto-term` is set (already in scripts); don't pipe docker output through `tee` in background |
| Permission denied on output dir | Pre-create output dir as your user before docker run |
| Empty trajectory | Check `slam.log` for tracking loss; try lower `FRAME_SKIP` or adjust masks |
| Maps don't align visually | Verify Sim(3) inlier count in log; increase overlap between scans |
| Correspondence all black | Increase `CORR_MAX_DISTANCE_M` or check poses in `correspondence_pairs.json` |

---

## Upstream

Based on [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam). Kodifly changes are limited to `kodifly/`; core SLAM is unchanged.
