# stella-vslam-vpa (Kodifly)

Private Kodifly fork of [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam) for **two-scan visual positioning and alignment** on equirectangular (Insta360) construction-site captures.

Build independent SLAM maps for two runs, localize one scan in the other, estimate **Sim(3)** (scale + pose), and export a standard review bundle (point clouds, camera spheres, correspondence images).

**Detailed documentation:** [`kodifly/README.md`](kodifly/README.md)

---

## Concept

### The problem

You walk the same construction site twice (run1 and run2). Each pass produces hundreds of equirectangular images. The two scans:

- Live in **different coordinate systems** (each SLAM map picks its own origin and orientation)
- May have **different scale** (monocular SLAM has metric drift)
- May show **different appearance** (new walls, moved equipment, lighting changes)

The goal is to put both scans in one reference frame, find **where they overlap**, and produce review artifacts (aligned maps, pose-matched image pairs).

### The approach: independent maps, then bridge the gap

We deliberately **do not** SLAM both runs into one map from the start. The scene can change between visits; a single shared map would be fragile.

Instead:

1. **Build two independent maps** — each run gets its own sparse point cloud and camera trajectory.
2. **Localize run1 inside run2's map** — for frames that see the same physical places, stella_vslam estimates where run1 cameras sit in run2's coordinate frame (without adding new map structure).
3. **Estimate Sim(3)** — for every frame that localized well, we now have two poses for the *same* image: one from run1's own SLAM, one from localization in run2. Pairs of poses constrain a **similarity transform** (uniform scale + rotation + translation) that warps run1 into run2's frame.
4. **Export and correspond** — apply the transform to maps and trajectories; pair images by **aligned 3D proximity** (geometry), not pixel similarity.

Run2 is always the **reference** (target). Run1 is warped into run2.

### Why localization instead of visual place matching?

Cross-run image matching breaks on construction sites because appearance changes. Localization reuses run2's existing 3D structure: if run1's features align with run2's map, we get a pose even when the site looks different. We then filter to high-confidence pairs (low residual, top-K) before computing Sim(3).

Correspondence images use **pose distance after alignment**, not ORB matching between runs — so "same area, changed scene" is handled better than naive visual pairing.

### Coordinate frames (high level)

```mermaid
flowchart LR
  subgraph run1_native["Run1 native SLAM frame"]
    M1["Map 1 + trajectory"]
  end
  subgraph run2_native["Run2 native SLAM frame (reference)"]
    M2["Map 2 + trajectory"]
  end
  subgraph overlap["Overlap frames"]
  P["Same image seen in both runs"]
  end
  M1 --> P
  M2 --> P
  P --> S["Sim(3): scale s, rotation R, translation t"]
  S --> A["Run1 aligned = s·R·X + t"]
  A --> M2
```

### End-to-end pipeline

```mermaid
flowchart TB
  subgraph inputs["Inputs"]
    I1["Run1 images / video"]
    I2["Run2 images / video"]
  end

  subgraph slam["Step 1–2: Independent SLAM"]
    S1["SLAM run1 → map1, traj1"]
    S2["SLAM run2 → map2, traj2"]
  end

  subgraph loc["Step 3: Localization"]
    L["Run1 frames in map2\n(disable mapping)"]
    L --> Pairs["Pose pairs:\n(run1 pose, localized pose in map2)"]
  end

  subgraph align["Step 4: Sim(3) alignment"]
    F["Filter: residual threshold, top-K"]
    F --> Sim3["RANSAC Sim(3)"]
    Sim3 --> T["Transform run1 → run2 frame"]
  end

  subgraph export["Step 5: Final export"]
    E1["unaligned/ — native clouds + cameras"]
    E2["aligned/ — warped run1 + reference run2"]
    E3["frames_used/ — SLAM-tracked images"]
    E4["correspondence/ — pose-nearest image pairs"]
    E5["correspondence_pairs.json"]
  end

  I1 --> S1
  I2 --> S2
  S1 --> L
  S2 --> L
  S1 --> Pairs
  Pairs --> F
  T --> E1
  T --> E2
  T --> E3
  T --> E4
  T --> E5
```

### Correspondence logic

For each run1 frame with a valid pose (after Sim(3)):

1. Transform run1 camera position into run2's frame.
2. Find the nearest run2 camera by 3D distance (duplicate matches allowed).
3. If distance ≤ threshold → stack run1 image (top) and run2 image (bottom).
4. If too far → black placeholder for run2 (no reliable overlap).

Distances are in SLAM units; the threshold (`CORR_MAX_DISTANCE_M`) is tuned per site.

---

## What this fork adds

| Component | Location |
|-----------|----------|
| Full alignment pipeline | `kodifly/scripts/align_scans_via_localization.sh` |
| Single SLAM + export | `kodifly/scripts/run_and_export_slam.sh` |
| Localization in existing map | `kodifly/scripts/localize_in_map.sh` |
| Python tooling | `kodifly/pipeline/` |
| Run outputs | `$OUTPUT_ROOT` (default: `dataset/site_runs/`, gitignored) |
| Upstream Docker / install | `scripts/ubuntu/` |

---

## Prerequisites

- Linux workstation with **NVIDIA GPU**
- **Docker** + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Python 3.10+ with `open3d`, `opencv-python`, `numpy`, `scipy`, `msgpack`
- `ffmpeg` (optional, for MP4 → frame extraction)

---

## Setup

```bash
git clone --recursive git@github.com:Kodifly/stella-vslam-vpa.git
cd stella-vslam-vpa

./scripts/ubuntu/build_stella_vslam_docker.sh
./scripts/ubuntu/download_sampledata.sh    # ORB vocabulary → vocab/
```

---

## Quick start

Run the full pipeline (SLAM × 2 → localization → Sim(3) → export):

```bash
FRAME_SKIP=15 ./kodifly/scripts/align_scans_via_localization.sh \
  /path/to/run1_images_or_video \
  /path/to/run2_images_or_video \
  run1 run2
```

- **run1** = source (smaller / earlier scan)
- **run2** = target / reference frame

**Results:** `$OUTPUT_ROOT/<run1>_final/` (default: `dataset/site_runs/run1_final/`)

```bash
# Custom output location:
OUTPUT_ROOT=/data/vpa ./kodifly/scripts/align_scans_via_localization.sh \
  /path/to/run1 /path/to/run2 run1 run2
# → /data/vpa/run1_final/
```

### Example with MP4 videos

```bash
mkdir -p /tmp/run1_frames /tmp/run2_frames
ffmpeg -i ~/Downloads/run1.MP4 -q:v 2 /tmp/run1_frames/frame_%04d.jpg
ffmpeg -i ~/Downloads/run2.MP4 -q:v 2 /tmp/run2_frames/frame_%04d.jpg

FRAME_SKIP=15 ./kodifly/scripts/align_scans_via_localization.sh \
  /tmp/run1_frames /tmp/run2_frames site_run1 site_run2
```

---

## Final export layout

Under `$OUTPUT_ROOT` (default `dataset/site_runs/`):

```
$OUTPUT_ROOT/<source_name>_final/
├── unaligned/                  # Native-frame point clouds + camera sphere PLYs
├── aligned/                    # Run1 warped into run2 + sim3.json
├── frames_used/                # SLAM-tracked source images + index JSON
│   ├── run1/
│   └── run2/
├── correspondence/             # Top/bottom image pairs (JPG)
├── correspondence_pairs.json # Pair index with distances
└── manifest.json
```

### CloudCompare

Load from `aligned/`:

- `run1_aligned_with_run2.ply`
- `run1_cameras_aligned_spheres.ply` (purple)
- `run2_cameras_spheres.ply` (red)

---

## Common environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OUTPUT_ROOT` | `dataset/site_runs` | Root for all SLAM runs, alignment files, and final export |
| `KODIFLY_OUTPUT_DIR` | (same) | Alias for `OUTPUT_ROOT` |
| `FRAME_SKIP` | `1` | Process every Nth frame (`15` ≈ 2 fps from 30 fps video) |
| `CORR_MAX_DISTANCE_M` | `0.35` | Max aligned-pose distance for correspondence pairs |
| `MAX_RESIDUAL_M` | `0.5` | Max localization residual for Sim(3) pairs |
| `FINAL_EXPORT_DIR` | `$OUTPUT_ROOT/<source>_final` | Override final bundle path only |

---

## Visualization

```bash
# Uses OUTPUT_ROOT env or dataset/site_runs by default
python3 kodifly/pipeline/visualize_maps.py \
  --run1 site_run1 --run2 site_run2

# Explicit output root:
python3 kodifly/pipeline/visualize_maps.py \
  --output-root /data/vpa \
  --run1 site_run1 --run2 site_run2
```

---

## Pipeline stages (manual)

```bash
# 1. SLAM only
FRAME_SKIP=15 ./kodifly/scripts/run_and_export_slam.sh run1 /path/to/run1

# 2. Localize run1 in run2 map
FRAME_SKIP=15 ./kodifly/scripts/localize_in_map.sh \
  /path/to/run1 "$OUTPUT_ROOT/run2" "$OUTPUT_ROOT/run1_in_run2"

# 3. Sim(3) alignment
python3 kodifly/pipeline/align_via_localization.py \
  --source-dir "$OUTPUT_ROOT/run1" \
  --target-dir "$OUTPUT_ROOT/run2" \
  --localization-dir "$OUTPUT_ROOT/run1_in_run2" \
  --output-json "$OUTPUT_ROOT/run1_to_run2_sim3.json" \
  --aligned-pcd "$OUTPUT_ROOT/run1_aligned_to_run2.ply"

# 4. Final export bundle
python3 kodifly/pipeline/export_final_results.py \
  --export-dir "$OUTPUT_ROOT/run1_final" \
  --small-run-dir "$OUTPUT_ROOT/run1" \
  --large-run-dir "$OUTPUT_ROOT/run2" \
  --sim3-json "$OUTPUT_ROOT/run1_to_run2_sim3.json" \
  --small-images /path/to/run1 \
  --large-images /path/to/run2 \
  --frame-skip 15
```

---

## Configuration

Camera and SLAM parameters for **3840×1920 equirectangular** captures:

```
kodifly/pipeline/camera_dense.yaml
```

Adjust mask rectangles if tracking is poor (poles, tripod, dynamic site areas).

---

## Upstream

Core SLAM is unchanged from [stella-cv/stella_vslam](https://github.com/stella-cv/stella_vslam).

- Upstream docs: https://stella-cv.readthedocs.io/
- License: BSD 2-Clause (see `LICENSE`)

Kodifly-specific changes are in `kodifly/`. Upstream stella_vslam source and Docker helpers remain at the repo root.
