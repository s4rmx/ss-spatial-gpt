"""Paths and hyperparameters for alignment robustness experiments.

All methods operate on existing Stella artifacts from a finished run
(no Docker / SLAM rerun required).
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
EXPERIMENTS_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = EXPERIMENTS_DIR.parent
VSLAM_PIPELINE = PIPELINE_ROOT / "vslam" / "kodifly" / "pipeline"

# Default finished Stella run (maaksons-003). Override RUN_ID if needed.
RUN_ID = "maaksons-003"
DATA_ROOT = PIPELINE_ROOT / "data" / "runs" / RUN_ID / "stella"

# Stella artifact paths (relative to DATA_ROOT)
SOURCE_DIR = DATA_ROOT / "scan1"
TARGET_DIR = DATA_ROOT / "scan2"
LOCALIZATION_DIR = DATA_ROOT / "scan1_in_scan2"
SIM3_JSON = DATA_ROOT / "scan1_to_scan2_sim3.json"
LOCALIZATION_CSV = DATA_ROOT / "scan1_to_scan2_localization_pairs.csv"
FINAL_EXPORT = DATA_ROOT / "scan1_final"
ALIGNED_DIR = FINAL_EXPORT / "aligned"

SOURCE_PCD = SOURCE_DIR / "pointcloud.ply"
TARGET_PCD = TARGET_DIR / "pointcloud.ply"
# Preferred: already-viewer-framed clouds from final export
ALIGNED_SOURCE_PCD = ALIGNED_DIR / "run1_aligned_pointcloud.ply"
ALIGNED_TARGET_PCD = ALIGNED_DIR / "run2_pointcloud.ply"

# Optional: raw videos referenced by the plan (not required for notebook math)
SCAN1_VIDEO = PIPELINE_ROOT.parent / "two_scan_site" / "scan1.MP4"
SCAN2_VIDEO = PIPELINE_ROOT.parent / "two_scan_site" / "scan2.MP4"

# Notebook outputs
OUT_DIR = EXPERIMENTS_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Per-method aligned camera trajectories / sim3 (CloudCompare-friendly PLYs)
PCD_DIR = EXPERIMENTS_DIR / "pcds"
PCD_DIR.mkdir(parents=True, exist_ok=True)

# Camera sphere export (matches production style roughly; no open3d required)
CAMERA_SPHERE_RADIUS = 0.05
CAMERA_SPHERE_RESOLUTION = 6  # low-res for fast export
CAMERA_SUBSAMPLE = 1  # keep every Nth pose
RUN1_CAMERA_COLOR = (0.85, 0.25, 0.15)  # scan1 aligned
RUN2_CAMERA_COLOR = (0.15, 0.45, 0.90)  # scan2 reference

# ---------------------------------------------------------------------------
# Baseline defaults (match align_via_localization.py / production)
# ---------------------------------------------------------------------------
BASELINE_MAX_RESIDUAL_M = 0.5
BASELINE_RANSAC_THRESH_M = 1.0
BASELINE_TOP_K = 0  # 0 = keep all pairs under residual threshold
BASELINE_RANSAC_ITERS = 5000
BASELINE_SEED = 0

# ---------------------------------------------------------------------------
# Method 1 — residual threshold sweep
# ---------------------------------------------------------------------------
THRESHOLD_SWEEP = [0.05, 0.1, 0.2, 0.5]

# ---------------------------------------------------------------------------
# Method 2 — spatially stratified top-K
# ---------------------------------------------------------------------------
STRATIFIED_N_BINS = 10
STRATIFIED_TOP_K_PER_BIN = 5
STRATIFIED_MAX_RESIDUAL_M = 0.5  # still gate bad localizations
STRATIFIED_RANSAC_THRESH_M = 1.0

# ---------------------------------------------------------------------------
# Method 3 — gravity-constrained Sim(3)
# Viewer frame uses Y-up after to_viewer_position (Y,Z flipped from SLAM).
# Gravity axis index in viewer coords: 1 = Y.
# ---------------------------------------------------------------------------
GRAVITY_AXIS = 1
GRAVITY_MAX_RESIDUAL_M = 0.5
GRAVITY_RANSAC_THRESH_M = 1.0

# ---------------------------------------------------------------------------
# Method 4 — ICP refinement
# ---------------------------------------------------------------------------
ICP_MAX_CORRESPONDENCE_DISTANCE = 0.5  # SLAM units
ICP_MAX_ITERATION = 50
ICP_VOXEL_SIZE = 0.05  # downsample for speed; None = no downsample

# ---------------------------------------------------------------------------
# Methods to include in summary
# ---------------------------------------------------------------------------
METHODS = [
    "baseline",
    "threshold_sweep",
    "stratified",
    "gravity",
    "icp",
]
