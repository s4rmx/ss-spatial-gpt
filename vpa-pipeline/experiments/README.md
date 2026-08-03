# Alignment robustness experiments

Compare the production Sim(3) alignment baseline (Stella independent maps + localize + Umeyama/RANSAC) against more robust pair-selection and refinement strategies.

Uses **existing** Stella artifacts from a finished run — no Docker, no SLAM rerun, no GPU required for Methods B–3. Method 4 (ICP) needs `open3d`.

## Layout

```text
experiments/
├── README.md
├── requirements.txt
├── config.py                      # paths + hyperparameters
├── alignment_comparison.ipynb     # all experiments
├── outputs/                       # plots / tables written by the notebook
└── pcds/                          # per-method aligned camera trajectories (PLY)
    ├── run2_cameras_spheres.ply   # shared scan2 reference
    ├── baseline/
    │   ├── run1_cameras_aligned_spheres.ply
    │   ├── run1_cameras_aligned_points.ply
    │   ├── run1_cameras_aligned.tum
    │   └── sim3.json
    ├── stratified/
    ├── gravity/
    └── icp/
```

In CloudCompare: load Stella `run2_pointcloud.ply` + `pcds/run2_cameras_spheres.ply` + one method's `run1_cameras_aligned_spheres.ply` to judge overlap.

## Data

Default run: `data/runs/maaksons-003/stella/` (set `RUN_ID` in `config.py`).

Required artifacts:

| Path under `stella/` | Role |
|----------------------|------|
| `scan1/`, `scan2/` | Independent SLAM trajectories + point clouds |
| `scan1_in_scan2/` | Localization of scan1 images in scan2 map |
| `scan1_to_scan2_sim3.json` | Stored baseline transform (verification) |
| `scan1_to_scan2_localization_pairs.csv` | Per-frame residuals |
| `scan1_final/aligned/*.ply` | Viewer-frame clouds for ICP |

Raw videos `two_scan_site/scan1.MP4` and `scan2.MP4` are referenced in `config.py` for provenance only; the notebook does not decode them.

## Setup

Core deps (Methods B–3 + numpy ICP fallback for Method 4) work on **Python 3.13**:

```bash
cd /home/kodifly/Desktop/vpa-maaksons/vpa-pipeline/experiments
pip install -r requirements.txt
jupyter notebook alignment_comparison.ipynb
```

**Open3D note:** `open3d` has **no PyPI wheel for Python 3.13**. The notebook falls back to a NumPy point-to-point ICP if Open3D is missing. For the real Open3D path, use 3.10–3.12:

```bash
conda create -n vpa-align-exp python=3.11 -y
conda activate vpa-align-exp
pip install -r requirements.txt "open3d>=0.17"
python -m ipykernel install --user --name vpa-align-exp --display-name "vpa-align-exp"
```

## Methods

| Tag | Idea |
|-----|------|
| **B baseline** | Residual ≤ 0.5, global RANSAC Umeyama (matches `align_via_localization.py`) |
| **1 threshold sweep** | Same pipeline at 0.05 / 0.1 / 0.2 / 0.5 residual gates |
| **2 stratified** | Bin trajectory by arc length; top-K pairs per bin |
| **3 gravity** | Fix gravity axis; estimate yaw + scale + translation |
| **4 ICP** | Seed with baseline Sim(3); Open3D point-to-point ICP |

## Out of scope (noted in notebook)

- Re-running Stella localization with DINOv2 / SuperPoint
- Change-region masking before localization
- Multi-session joint SLAM
