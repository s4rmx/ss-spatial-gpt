"""Site VPA pipeline utilities — Stella/kodifly geometry + DINOv2 VPR + DTW + SSIM.

No LingBot dependencies. Reference frame: scan2 (run2) is fixed; scan1 is warped
into run2 via Stella Sim(3).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# slam_log is vendored beside this file in packages/matching/
_MATCHING_DIR = Path(__file__).resolve().parent
if str(_MATCHING_DIR) not in sys.path:
    sys.path.insert(0, str(_MATCHING_DIR))
from slam_log import tracked_frame_ids  # noqa: E402

# Viewer frame convention (matches kodifly coord_frames.py).
VIEWER_ALIGN = np.diag([1.0, -1.0, -1.0, 1.0])


def resolve_stella_path(raw: str | Path, export_dir: Path) -> Path:
    """Resolve absolute host paths written into Stella manifest.json.

    Stella runs on the host and records `/home/.../data/runs/...` paths. Matching
    (and later stages) often run in Docker with `./data` mounted at
    ``VPA_DATA_ROOT`` (default `/data`), so those host paths do not exist.
    """
    p = Path(raw)
    if p.exists():
        return p.resolve()

    export_dir = Path(export_dir).resolve()
    stella_root = export_dir.parent  # .../stella (sibling of scan1_final)

    # Same basename under Stella output root (scan1, scan2, *.json / *.csv).
    by_name = stella_root / p.name
    if by_name.exists():
        return by_name.resolve()

    data_root = Path(os.environ.get("VPA_DATA_ROOT", "/data"))
    s = str(p)
    for key, sub in (("/runs/", "runs"), ("/incoming/", "incoming")):
        if key in s:
            remapped = data_root / sub / s.split(key, 1)[1]
            if remapped.exists():
                return remapped.resolve()

    # Preserve trailing relative segments under stella/ (e.g. stella/scan1).
    parts = p.parts
    if "stella" in parts:
        idx = parts.index("stella")
        under = stella_root.joinpath(*parts[idx + 1 :])
        if under.exists():
            return under.resolve()

    raise FileNotFoundError(
        f"Manifest path not available in this environment: {p}\n"
        f"Tried: {by_name}\n"
        f"Set VPA_DATA_ROOT (got {data_root}) so host .../data maps to the container mount."
    )


def to_viewer_position(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim == 1:
        return (VIEWER_ALIGN @ np.append(xyz, 1.0))[:3]
    hom = np.hstack([xyz, np.ones((len(xyz), 1))])
    return ((VIEWER_ALIGN @ hom.T).T)[:, :3]


def load_tum_positions(path: Path) -> np.ndarray:
    poses: list[list[float]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            poses.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not poses:
        raise RuntimeError(f"No poses in {path}")
    return np.asarray(poses, dtype=np.float64)


def load_pose_map_from_tum(run_dir: Path) -> dict[int, np.ndarray]:
    """SLAM frame id -> position in exported viewer frame."""
    frame_ids = tracked_frame_ids(run_dir / "slam.log")
    positions = load_tum_positions(run_dir / "frame_trajectory.tum")
    if len(frame_ids) != len(positions):
        raise RuntimeError(
            f"Pose/frame mismatch in {run_dir}: {len(frame_ids)} IDs vs {len(positions)} poses"
        )
    return {fi: to_viewer_position(positions[idx]) for idx, fi in enumerate(frame_ids)}


def apply_sim3_to_positions(pos: np.ndarray, sim3_4x4: np.ndarray) -> np.ndarray:
    """Apply 4x4 Sim(3) transform (source -> target) to Nx3 positions."""
    pos = np.asarray(pos, dtype=np.float64)
    T = np.asarray(sim3_4x4, dtype=np.float64)
    hom = np.hstack([pos, np.ones((len(pos), 1))])
    return (hom @ T.T)[:, :3]


def load_sim3_json(path: Path) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "transform_4x4_source_to_target" in data:
        return np.asarray(data["transform_4x4_source_to_target"], dtype=np.float64)
    return np.asarray(data, dtype=np.float64)


def _read_frames_index(frames_dir: Path) -> dict[str, Any]:
    index_path = frames_dir / "frames_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    return json.loads(index_path.read_text(encoding="utf-8"))


def _localization_csv_path(export_dir: Path, manifest: dict[str, Any]) -> Path | None:
    small = resolve_stella_path(manifest["small_run_dir"], export_dir)
    parent = small.parent
    for pattern in ("*_localization_pairs.csv", "scan*_to_*_localization_pairs.csv"):
        matches = sorted(parent.glob(pattern))
        if matches:
            return matches[-1]
    sim3 = manifest.get("sim3_json")
    if sim3:
        stem = Path(sim3).stem.replace("_sim3", "_localization_pairs")
        candidate = parent / f"{stem}.csv"
        if candidate.exists():
            return candidate
    return None


def load_stella_bundle(export_dir: Path) -> dict[str, Any]:
    """Load kodifly final export bundle for site VPA (run1=scan1, run2=scan2 reference)."""
    export_dir = export_dir.resolve()
    manifest_path = export_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    small_run = resolve_stella_path(manifest["small_run_dir"], export_dir)
    large_run = resolve_stella_path(manifest["large_run_dir"], export_dir)

    sim3_path = export_dir / "aligned" / "sim3.json"
    if not sim3_path.exists():
        sim3_path = resolve_stella_path(manifest["sim3_json"], export_dir)
    sim3_4x4 = load_sim3_json(sim3_path)

    idx1 = _read_frames_index(export_dir / "frames_used" / "run1")
    idx2 = _read_frames_index(export_dir / "frames_used" / "run2")

    image_paths1 = [export_dir / "frames_used" / "run1" / row["exported_as"] for row in idx1["frames"]]
    image_paths2 = [export_dir / "frames_used" / "run2" / row["exported_as"] for row in idx2["frames"]]
    slam_frames1 = [int(row["slam_frame"]) for row in idx1["frames"]]
    slam_frames2 = [int(row["slam_frame"]) for row in idx2["frames"]]
    source_indices1 = [int(row["source_index"]) for row in idx1["frames"]]
    source_indices2 = [int(row["source_index"]) for row in idx2["frames"]]

    pose_map1 = load_pose_map_from_tum(small_run)
    pose_map2 = load_pose_map_from_tum(large_run)

    poses1 = np.asarray([pose_map1[sf] for sf in slam_frames1], dtype=np.float64)
    poses2 = np.asarray([pose_map2[sf] for sf in slam_frames2], dtype=np.float64)
    poses1_aligned = apply_sim3_to_positions(poses1, sim3_4x4)

    corr_path = export_dir / "correspondence_pairs.json"
    correspondence = {}
    if corr_path.exists():
        correspondence = json.loads(corr_path.read_text(encoding="utf-8"))

    loc_csv = _localization_csv_path(export_dir, manifest)

    aligned = export_dir / "aligned"
    ply_paths = {
        "run1_aligned_with_run2": aligned / "run1_aligned_with_run2.ply",
        "run1_aligned_pointcloud": aligned / "run1_aligned_pointcloud.ply",
        "run2_pointcloud": aligned / "run2_pointcloud.ply",
        "run1_cameras_aligned_spheres": aligned / "run1_cameras_aligned_spheres.ply",
        "run2_cameras_spheres": aligned / "run2_cameras_spheres.ply",
        "unaligned_run1": export_dir / "unaligned" / "run1_pointcloud.ply",
        "unaligned_run2": export_dir / "unaligned" / "run2_pointcloud.ply",
    }

    return {
        "export_dir": export_dir,
        "manifest": manifest,
        "sim3_4x4": sim3_4x4,
        "sim3_path": sim3_path,
        "small_run_dir": small_run,
        "large_run_dir": large_run,
        "image_paths1": image_paths1,
        "image_paths2": image_paths2,
        "slam_frames1": slam_frames1,
        "slam_frames2": slam_frames2,
        "source_indices1": source_indices1,
        "source_indices2": source_indices2,
        "poses1_viewer": poses1,
        "poses2_viewer": poses2,
        "poses1_aligned": poses1_aligned,
        "correspondence_pairs": correspondence,
        "localization_csv": loc_csv,
        "ply_paths": ply_paths,
        "n1": len(image_paths1),
        "n2": len(image_paths2),
    }


def build_overlap_mask(
    n1: int,
    n2: int,
    run1_slam_ids: list[int],
    loc_pairs_csv: Path | None,
    max_residual_m: float,
) -> np.ndarray:
    """Boolean mask (n1, n2): True where DTW is allowed.

    Rows for run1 frames outside the localization overlap band are False.
    """
    in_overlap: set[int] = set()
    if loc_pairs_csv is not None and loc_pairs_csv.exists():
        with loc_pairs_csv.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    residual = float(row["pose_residual_m"])
                    frame = int(row["frame"])
                except (KeyError, ValueError):
                    continue
                if residual <= max_residual_m:
                    in_overlap.add(frame)
    else:
        in_overlap = set(run1_slam_ids)

    row_ok = np.array([sf in in_overlap for sf in run1_slam_ids], dtype=bool)
    mask = np.broadcast_to(row_ok[:, None], (n1, n2)).copy()
    return mask


def load_images_rgb(
    paths: list[Path],
    max_frames: int | None = None,
    max_side: int | None = 1024,
) -> np.ndarray:
    """Load images as float32 RGB in [0, 1], shape (N, H, W, 3).

    Full equirect SLAM frames are large (3840x1920). Downscale with ``max_side``
    to avoid OOM when holding an entire run in memory.
    """
    imgs: list[np.ndarray] = []
    for i, p in enumerate(paths):
        if max_frames is not None and i >= max_frames:
            break
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if max_side is not None:
            h, w = rgb.shape[:2]
            longest = max(h, w)
            if longest > max_side:
                scale = max_side / longest
                rgb = cv2.resize(
                    rgb,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )
        imgs.append(rgb)
    if not imgs:
        raise RuntimeError("No images loaded")
    return np.stack(imgs, axis=0)


def _read_rgb_for_embed(path: Path, max_side: int = 1024) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / longest
        rgb = cv2.resize(
            rgb,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def embed_frames_dinov2(
    images: np.ndarray | list[Path],
    model_name: str = "dinov2_vitl14",
    cache_path: str | Path | None = None,
    batch_size: int = 4,
    device: str | None = None,
    load_max_side: int = 1024,
) -> np.ndarray:
    """Embed equirect frames with DINOv2 ViT-L (torch.hub). Returns L2-normalised (N, 1024).

    Pass a list of image paths to stream from disk in batches (recommended for
  full-resolution equirect exports). Pass a preloaded array only for small sets.
    """
    import torch
    import torch.nn.functional as F

    cache_path = Path(cache_path) if cache_path is not None else None
    if cache_path is not None and cache_path.exists():
        print(f"  Loading cached VPR embeddings from {cache_path}")
        return np.load(str(cache_path)).astype(np.float32)

    paths: list[Path] | None = None
    if isinstance(images, list):
        paths = [Path(p) for p in images]
        n = len(paths)
    else:
        n = len(images)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"  Loading DINOv2 {model_name} on {device} ...")
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    all_embeds: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            if paths is not None:
                batch_np = np.stack(
                    [_read_rgb_for_embed(paths[i], load_max_side) for i in range(start, min(start + batch_size, n))],
                    axis=0,
                )
            else:
                batch_np = images[start : start + batch_size]
            batch = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2).to(device)
            batch = (batch - mean) / std
            if batch.shape[2] != 518 or batch.shape[3] != 518:
                batch = F.interpolate(batch, size=(518, 518), mode="bilinear", align_corners=False)
            out = model.forward_features(batch)
            cls = out["x_norm_clstoken"]
            cls = cls / cls.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_embeds.append(cls.cpu().float().numpy())
            if (start // batch_size) % 5 == 0:
                print(f"    embedded {min(start + batch_size, n)}/{n} frames", end="\r")

    print()
    model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    embeds = np.concatenate(all_embeds, axis=0).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_path), embeds)
        print(f"  Cached VPR embeddings -> {cache_path}")
    return embeds


def estimate_pose_step_scale(poses1: np.ndarray, poses2: np.ndarray) -> float:
    """Robust median inter-frame spacing across both trajectories (viewer units)."""
    steps = np.concatenate(
        [
            np.linalg.norm(np.diff(poses1, axis=0), axis=1),
            np.linalg.norm(np.diff(poses2, axis=0), axis=1),
        ]
    )
    positive = steps[steps > 0]
    if len(positive) == 0:
        return 1.0
    return float(np.median(positive))


def estimate_max_pose_cost_norm(
    poses1: np.ndarray,
    poses2: np.ndarray,
    path_frac: float = 0.15,
) -> float:
    """Normaliser for pose cost in hybrid DTW (fraction of longest trajectory path)."""

    def _path_len(p: np.ndarray) -> float:
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        return float(d.sum()) if len(d) else 0.0

    length = max(_path_len(poses1), _path_len(poses2))
    return max(length * path_frac, 1e-6)


def soft_pose_factor(
    pose_m: float,
    pose_tol: float,
    pose_factor_floor: float = 0.0,
) -> float:
    """Scale-invariant geometric weight: 1 at zero distance, soft decay beyond pose_tol."""
    ratio = pose_m / max(pose_tol, 1e-9)
    factor = 1.0 / (1.0 + ratio**2)
    if pose_factor_floor > 0.0:
        factor = max(factor, pose_factor_floor)
    return float(factor)


def build_hybrid_cost(
    pose1_aligned: np.ndarray,
    pose2: np.ndarray,
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    w_pose: float = 0.35,
    w_vpr: float = 0.65,
    band_frac: float = 0.25,
    overlap_mask: np.ndarray | None = None,
    max_pose_m: float | None = None,
    pose_cost_path_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid DTW cost: w_pose * normalised pose dist + w_vpr * (1 - cosim)."""
    if max_pose_m is None:
        max_pose_m = estimate_max_pose_cost_norm(pose1_aligned, pose2, pose_cost_path_frac)

    n, m = len(embeds1), len(embeds2)
    sim = (embeds1 @ embeds2.T).astype(np.float64)
    vpr_cost = 1.0 - sim

    d = np.linalg.norm(pose1_aligned[:, None, :] - pose2[None, :, :], axis=2)
    pose_cost = np.clip(d / max(max_pose_m, 1e-6), 0.0, 1.0)

    cost = w_pose * pose_cost + w_vpr * vpr_cost

    if 0.0 < band_frac < 1.0:
        band = int(np.ceil(band_frac * max(n, m)))
        i_idx = np.arange(n, dtype=np.float64)[:, None]
        j_idx = np.arange(m, dtype=np.float64)[None, :]
        j_center = i_idx * (m - 1) / max(n - 1, 1.0)
        outside = np.abs(j_idx - j_center) > band
        cost[outside] = np.inf

    if overlap_mask is not None:
        cost = cost.copy()
        cost[~overlap_mask] = np.inf

    return cost.astype(np.float64), d.astype(np.float64)


def dtw_path_open_ended(cost: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Open-ended subsequence DTW — scan2 may start/end anywhere.

    Scan1 rows before the first finite-cost row (e.g. outside localization overlap)
    are skipped for DP seeding so masked rows do not block the whole path.
    """
    n, m = cost.shape
    INF = np.inf
    d = np.full((n, m), INF)

    row_has_finite = np.any(np.isfinite(cost) & (cost < INF), axis=1)
    if not row_has_finite.any():
        print("[warn] dtw_path_open_ended: no finite-cost cells in matrix")
        return [], d

    start_i = int(np.argmax(row_has_finite))
    end_i = int(n - 1 - np.argmax(row_has_finite[::-1]))

    d[start_i, :] = cost[start_i, :]

    for i in range(start_i + 1, n):
        for j in range(m):
            c = cost[i, j]
            if c == INF:
                continue
            prev_up = d[i - 1, j]
            prev_diag = d[i - 1, j - 1] if j > 0 else INF
            prev_left = d[i, j - 1] if j > 0 else INF
            best_prev = min(prev_up, prev_diag, prev_left)
            if best_prev < INF:
                d[i, j] = c + best_prev

    reachable = np.isfinite(d) & (d < INF)
    if not reachable.any():
        print("[warn] dtw_path_open_ended: DP found no reachable cells")
        return [], d

    # Prefer ending on the last scan1 row; otherwise best reachable cell in-band.
    last_row = d[end_i, :]
    if np.any(np.isfinite(last_row) & (last_row < INF)):
        i_end = end_i
        j_end = int(np.argmin(np.where(np.isfinite(last_row), last_row, INF)))
    else:
        i_end, j_end = np.unravel_index(
            np.argmin(np.where(reachable, d, INF)),
            d.shape,
        )
        print(
            f"[warn] dtw_path_open_ended: last overlap row unreachable — "
            f"using endpoint ({i_end}, {j_end})"
        )

    path: list[tuple[int, int]] = []
    i, j = int(i_end), int(j_end)
    while i >= start_i:
        path.append((i, j))
        if i == start_i:
            break
        candidates: list[tuple[float, int, int]] = [(d[i - 1, j], i - 1, j)]
        if j > 0:
            candidates.append((d[i - 1, j - 1], i - 1, j - 1))
            candidates.append((d[i, j - 1], i, j - 1))
        _, ni, nj = min(candidates, key=lambda x: x[0])
        i, j = ni, nj

    path.reverse()
    return path, d


def _best_j_in_band(
    i: int,
    j_center: int,
    band: int,
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    pose_dists: np.ndarray,
    pose_tol: float,
    pose_factor_floor: float,
    overlap_mask: np.ndarray | None,
) -> int:
    n2 = len(embeds2)
    j0 = max(0, j_center - band)
    j1 = min(n2 - 1, j_center + band)
    best_j = int(np.clip(j_center, 0, n2 - 1))
    best_score = -1.0
    for jj in range(j0, j1 + 1):
        if overlap_mask is not None and not overlap_mask[i, jj]:
            continue
        cosim = float(np.clip(np.dot(embeds1[i], embeds2[jj]), -1.0, 1.0))
        pf = soft_pose_factor(float(pose_dists[i, jj]), pose_tol, pose_factor_floor)
        score = cosim * pf
        if score > best_score:
            best_score = score
            best_j = jj
    return best_j


def match_pairs_independent(
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    pose_dists: np.ndarray,
    overlap_mask: np.ndarray | None,
    pose_tol: float,
    band_frac: float,
    pose_factor_floor: float = 0.0,
) -> list[tuple[int, int]]:
    """Per run1 frame: best VPR x pose match in a Sakoe-Chiba band (no DTW ordering)."""
    n, m = len(embeds1), len(embeds2)
    band = int(np.ceil(band_frac * max(n, m)))
    path: list[tuple[int, int]] = []
    for i in range(n):
        if overlap_mask is not None and not overlap_mask[i].any():
            continue
        j_center = int(round(i * (m - 1) / max(n - 1, 1.0)))
        j = _best_j_in_band(
            i, j_center, band, embeds1, embeds2, pose_dists, pose_tol, pose_factor_floor, overlap_mask
        )
        path.append((i, j))
    return path


def refine_dtw_pairs_geometric(
    path: list[tuple[int, int]],
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    pose_dists: np.ndarray,
    pose_tol: float,
    band: int,
    pose_factor_floor: float = 0.0,
) -> list[tuple[int, int]]:
    """Refine run2 index locally around each anchor step using VPR x soft pose factor."""
    refined: list[tuple[int, int]] = []
    for i, j_anchor in path:
        best_j = _best_j_in_band(
            i, j_anchor, band, embeds1, embeds2, pose_dists, pose_tol, pose_factor_floor, None
        )
        refined.append((i, best_j))
    return refined


def compute_pair_confidences_hybrid(
    path: list[tuple[int, int]],
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    pose_dists: np.ndarray,
    pose_tol: float,
    pose_factor_floor: float = 0.0,
    dtw_path: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Per-pair confidence: VPR cosim x neighbourhood x soft scale-relative pose factor."""
    K = len(path)
    out: list[dict[str, Any]] = []

    for k, (i, j) in enumerate(path):
        cosim = float(np.clip(np.dot(embeds1[i], embeds2[j]), -1.0, 1.0))
        pose_m = float(pose_dists[i, j])
        pose_ratio = pose_m / max(pose_tol, 1e-9)

        if 0 < k < K - 1:
            i0, j0 = path[k - 1]
            i1, j1 = path[k + 1]
            s_prev = float(np.clip(np.dot(embeds1[i0], embeds2[j0]), -1.0, 1.0))
            s_next = float(np.clip(np.dot(embeds1[i1], embeds2[j1]), -1.0, 1.0))
            neigh = 1.0 / (1.0 + abs(cosim - (s_prev + s_next) * 0.5))
        else:
            neigh = 1.0

        pose_factor = soft_pose_factor(pose_m, pose_tol, pose_factor_floor)
        combined = float(cosim * neigh * pose_factor)

        entry: dict[str, Any] = {
            "run1_index": i,
            "run2_index": j,
            "vpr_cosim": cosim,
            "pose_dist_units": pose_m,
            "pose_ratio": float(pose_ratio),
            "pose_factor": pose_factor,
            "neighbourhood": neigh,
            "combined": combined,
        }
        if dtw_path is not None and k < len(dtw_path):
            anchor_j = int(dtw_path[k][1])
            entry["run2_index_anchor"] = anchor_j
            entry["run2_index_dtw"] = anchor_j  # backward compatible when anchor is DTW
            entry["run2_index_refined"] = j
        out.append(entry)
    return out


def summarize_matching_pairs(
    pairs: list[dict[str, Any]],
    anchor_path: list[tuple[int, int]],
    pose_dists: np.ndarray,
    conf_min: float,
) -> dict[str, Any]:
    """Aggregate stats for a matching run (confident subset + path geometry)."""
    conf = [p for p in pairs if p.get("combined", 0.0) >= conf_min]
    cosims = [p["vpr_cosim"] for p in pairs]
    pose_ratios = [p["pose_ratio"] for p in pairs]

    def _run2_steps(indices: list[int]) -> np.ndarray:
        if len(indices) < 2:
            return np.array([], dtype=np.float64)
        return np.diff(np.asarray(indices, dtype=np.float64))

    conf_j = [int(p["run2_index"]) for p in conf]
    anchor_j = [int(anchor_path[k][1]) for k in range(len(anchor_path)) if anchor_path[k][0] in {p["run1_index"] for p in conf}]
    anchor_by_i = {i: j for i, j in anchor_path}
    conf_anchor_j = [anchor_by_i[p["run1_index"]] for p in conf if p["run1_index"] in anchor_by_i]

    j_steps = _run2_steps(conf_j)
    anchor_steps = _run2_steps(conf_anchor_j)

    return {
        "path_length": len(pairs),
        "confident_pairs": len(conf),
        "mean_vpr_cosim": float(np.mean(cosims)) if cosims else 0.0,
        "median_vpr_cosim": float(np.median(cosims)) if cosims else 0.0,
        "median_pose_ratio": float(np.median(pose_ratios)) if pose_ratios else 0.0,
        "unique_run1_confident": len({p["run1_index"] for p in conf}),
        "unique_run2_confident": len(set(conf_j)),
        "unique_run2_anchor_confident": len(set(conf_anchor_j)),
        "run2_repeat_fraction": float(1.0 - len(set(conf_j)) / max(len(conf_j), 1)),
        "median_run2_index_step": float(np.median(j_steps)) if len(j_steps) else None,
        "median_run2_anchor_step": float(np.median(anchor_steps)) if len(anchor_steps) else None,
        "run2_backward_steps": int((j_steps < 0).sum()) if len(j_steps) else 0,
        "run2_zero_steps": int((j_steps == 0).sum()) if len(j_steps) else 0,
        "median_pose_dist_confident": float(
            np.median([p["pose_dist_units"] for p in conf])
        )
        if conf
        else None,
    }


def run_hybrid_matching(
    poses1_aligned: np.ndarray,
    poses2: np.ndarray,
    embeds1: np.ndarray,
    embeds2: np.ndarray,
    overlap_mask: np.ndarray,
    pose_tol: float,
    refine_band: int,
    pose_factor_floor: float,
    w_pose: float,
    w_vpr: float,
    band_frac: float,
    pose_cost_path_frac: float,
    conf_min: float,
    use_dtw: bool,
) -> dict[str, Any]:
    """Full hybrid matching pipeline for one mode (DTW or independent per-frame)."""
    cost, pose_dists = build_hybrid_cost(
        poses1_aligned,
        poses2,
        embeds1,
        embeds2,
        w_pose=w_pose,
        w_vpr=w_vpr,
        band_frac=band_frac,
        overlap_mask=overlap_mask,
        pose_cost_path_frac=pose_cost_path_frac,
    )
    d_mat = None
    if use_dtw:
        anchor_path, d_mat = dtw_path_open_ended(cost)
        mode = "dtw"
    else:
        anchor_path = match_pairs_independent(
            embeds1,
            embeds2,
            pose_dists,
            overlap_mask,
            pose_tol,
            band_frac,
            pose_factor_floor,
        )
        mode = "nodtw"

    refined_path = refine_dtw_pairs_geometric(
        anchor_path,
        embeds1,
        embeds2,
        pose_dists,
        pose_tol,
        refine_band,
        pose_factor_floor,
    )
    pairs = compute_pair_confidences_hybrid(
        refined_path,
        embeds1,
        embeds2,
        pose_dists,
        pose_tol,
        pose_factor_floor,
        dtw_path=anchor_path,
    )
    stats = summarize_matching_pairs(pairs, anchor_path, pose_dists, conf_min)
    stats["mode"] = mode
    stats["use_dtw"] = use_dtw
    return {
        "mode": mode,
        "use_dtw": use_dtw,
        "anchor_path": anchor_path,
        "refined_path": refined_path,
        "pairs": pairs,
        "pose_dists": pose_dists,
        "cost": cost,
        "d_mat": d_mat,
        "stats": stats,
    }


def attach_bundle_fields(
    pairs: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in pairs:
        i = int(p["run1_index"])
        j = int(p["run2_index"])
        out.append(
            {
                **p,
                "run1_source_index": bundle["source_indices1"][i],
                "run2_source_index": bundle["source_indices2"][j],
                "run1_slam_frame": bundle["slam_frames1"][i],
                "run2_slam_frame": bundle["slam_frames2"][j],
            }
        )
    return out


def evaluate_ssim_for_pairs(
    pairs: list[dict[str, Any]],
    images1: np.ndarray,
    images2: np.ndarray,
    conf_min: float,
    ssim_threshold: float,
    run2_key: str = "run2_index",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """SSIM on confident pairs; optionally use anchor run2 index via run2_key."""
    ssim_scores: list[float] = []
    change_candidates: list[dict[str, Any]] = []
    for p in pairs:
        if p.get("combined", 0.0) < conf_min:
            continue
        i = int(p["run1_index"])
        j = int(p[run2_key])
        score, _ = ssim_map_and_score(images1[i], images2[j])
        ssim_scores.append(score)
        row = {**p, "ssim": score, "ssim_run2_key": run2_key}
        if score < ssim_threshold:
            change_candidates.append(row)
    stats = {
        "ssim_threshold": ssim_threshold,
        "conf_min": conf_min,
        "ssim_run2_key": run2_key,
        "n_evaluated": len(ssim_scores),
        "mean_ssim": float(np.mean(ssim_scores)) if ssim_scores else None,
        "median_ssim": float(np.median(ssim_scores)) if ssim_scores else None,
        "n_change_candidates": len(change_candidates),
    }
    return stats, change_candidates


def compare_matching_runs(
    dtw_run: dict[str, Any],
    nodtw_run: dict[str, Any],
    dtw_ssim: dict[str, Any],
    nodtw_ssim: dict[str, Any],
    dtw_ssim_anchor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Side-by-side summary of DTW vs no-DTW matching."""
    return {
        "dtw": {**dtw_run["stats"], **dtw_ssim},
        "nodtw": {**nodtw_run["stats"], **nodtw_ssim},
        "dtw_video_anchor_ssim": dtw_ssim_anchor,
        "deltas": {
            "confident_pairs": dtw_run["stats"]["confident_pairs"] - nodtw_run["stats"]["confident_pairs"],
            "unique_run2_confident": dtw_run["stats"]["unique_run2_confident"]
            - nodtw_run["stats"]["unique_run2_confident"],
            "run2_repeat_fraction": dtw_run["stats"]["run2_repeat_fraction"]
            - nodtw_run["stats"]["run2_repeat_fraction"],
            "mean_ssim": (dtw_ssim.get("mean_ssim") or 0) - (nodtw_ssim.get("mean_ssim") or 0),
            "median_pose_dist_confident": (dtw_run["stats"].get("median_pose_dist_confident") or 0)
            - (nodtw_run["stats"].get("median_pose_dist_confident") or 0),
        },
    }


def plot_dtw_vs_nodtw_comparison(
    comparison: dict[str, Any],
    out_path: Path,
) -> None:
    """Bar chart comparing key DTW vs no-DTW metrics."""
    import matplotlib.pyplot as plt

    metrics = [
        ("confident_pairs", "Confident pairs"),
        ("unique_run2_confident", "Unique run2 (refined)"),
        ("run2_repeat_fraction", "run2 repeat frac"),
        ("mean_ssim", "Mean SSIM"),
        ("median_pose_dist_confident", "Median pose dist"),
        ("run2_backward_steps", "run2 backward steps"),
    ]
    dtw = comparison["dtw"]
    nodtw = comparison["nodtw"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, (key, label) in zip(axes, metrics):
        dv = dtw.get(key)
        nv = nodtw.get(key)
        if dv is None and nv is None:
            ax.set_visible(False)
            continue
        bars = ax.bar(["DTW", "no-DTW"], [dv or 0, nv or 0], color=["steelblue", "coral"])
        ax.set_title(label)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3f}" if isinstance(h, float) and h < 10 else f"{int(h)}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("DTW vs no-DTW matching comparison")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def ssim_map_and_score(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, np.ndarray]:
    from skimage.metrics import structural_similarity

    a = (np.clip(img_a, 0, 1) * 255).astype(np.uint8)
    b = (np.clip(img_b, 0, 1) * 255).astype(np.uint8)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    score, diff = structural_similarity(a, b, channel_axis=2, full=True)
    return float(score), diff


def put_label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 48), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (10, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def render_matched_pairs_video(
    pairs: list[dict[str, Any]],
    images1: np.ndarray,
    images2: np.ndarray,
    out_mp4: str | Path,
    fps: float = 5.0,
    conf_min: float = 0.45,
    source_indices1: list[int] | None = None,
    source_indices2: list[int] | None = None,
    run2_key: str = "run2_index",
) -> int:
    """Top=run1, bottom=run2 comparison video for confident pairs.

    run2_key: which pair field to use for the bottom image (e.g. run2_index_anchor).
    """
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    confident = [p for p in pairs if p.get("combined", 0.0) >= conf_min]
    if not confident:
        print("[warn] render_matched_pairs_video: no pairs above confidence threshold")
        return 0

    writer = None
    written = 0
    for p in confident:
        i = int(p["run1_index"])
        j = int(p[run2_key])
        top = (np.clip(images1[i], 0, 1) * 255).astype(np.uint8)
        bot = (np.clip(images2[j], 0, 1) * 255).astype(np.uint8)
        top_bgr = cv2.cvtColor(top, cv2.COLOR_RGB2BGR)
        bot_bgr = cv2.cvtColor(bot, cv2.COLOR_RGB2BGR)

        w = max(top_bgr.shape[1], bot_bgr.shape[1])
        if top_bgr.shape[1] != w:
            top_bgr = cv2.resize(top_bgr, (w, int(top_bgr.shape[0] * w / top_bgr.shape[1])))
        if bot_bgr.shape[1] != w:
            bot_bgr = cv2.resize(bot_bgr, (w, int(bot_bgr.shape[0] * w / bot_bgr.shape[1])))

        s1 = source_indices1[i] if source_indices1 else i
        s2 = source_indices2[j] if source_indices2 else j
        cosim = p.get("vpr_cosim", 0.0)
        ssim = p.get("ssim", float("nan"))
        label_top = f"run1 idx={i} src={s1}  cosim={cosim:.3f}  ssim={ssim:.3f}"
        label_bot = f"run2 idx={j} src={s2} ({run2_key})"
        frame = np.vstack([put_label(top_bgr, label_top), put_label(bot_bgr, label_bot)])

        if writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
        writer.write(frame)
        written += 1

    if writer is not None:
        writer.release()
    print(f"  Wrote {written} frames -> {out_mp4}")
    return written


def copy_stella_plys_to_outputs(bundle: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Symlink/copy Stella PLYs into unified outputs/ layout."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, Path] = {}

    copies = [
        ("scan1.ply", bundle["ply_paths"].get("unaligned_run1")),
        ("scan2.ply", bundle["ply_paths"].get("unaligned_run2")),
        ("step2_merged_aligned.ply", bundle["ply_paths"].get("run1_aligned_with_run2")),
        ("scan1/aligned_pointcloud.ply", bundle["ply_paths"].get("run1_aligned_pointcloud")),
        ("scan2/pointcloud.ply", bundle["ply_paths"].get("run2_pointcloud")),
    ]

    for name, src in copies:
        if src is None or not Path(src).exists():
            continue
        dst = out_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            dst.symlink_to(Path(src).resolve())
        except OSError:
            shutil.copy2(src, dst)
        mapping[name] = dst

    sim3_dst = out_dir / "step2_sim3_transform.json"
    sim3_src = bundle["sim3_path"]
    if not sim3_dst.exists():
        shutil.copy2(sim3_src, sim3_dst)
    mapping["step2_sim3_transform.json"] = sim3_dst
    return mapping


def trajectory_stats(centers: np.ndarray, name: str) -> dict[str, Any]:
    diffs = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return {
        "name": name,
        "n_frames": int(len(centers)),
        "path_length_m": float(diffs.sum()),
        "step_mean_m": float(diffs.mean()) if len(diffs) else 0.0,
        "step_std_m": float(diffs.std()) if len(diffs) else 0.0,
        "step_max_m": float(diffs.max()) if len(diffs) else 0.0,
        "bbox_extent_m": (centers.max(0) - centers.min(0)).tolist(),
    }


def write_ply_binary(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        f.write(rec.tobytes())
    return n


def export_pose_trajectory_ply(
    c1: np.ndarray,
    c2: np.ndarray,
    out_ply: Path,
) -> int:
    """Camera centres as coloured points: run1 blue, run2 red (both in same frame)."""
    n1, n2 = len(c1), len(c2)
    xyz = np.concatenate([c1, c2]).astype(np.float32)
    rgb = np.zeros((n1 + n2, 3), dtype=np.uint8)
    rgb[:n1] = [50, 120, 255]
    rgb[n1:] = [255, 80, 50]
    n = write_ply_binary(out_ply, xyz, rgb)
    print(f"  Pose trajectories: {n1} run1 (blue) + {n2} run2 (red) -> {out_ply}")
    return n


def plot_baseline_disagreement(
    dtw_pairs: list[dict[str, Any]],
    correspondence: dict[str, Any],
    source_indices1: list[int],
    source_indices2: list[int],
    out_path: Path,
    conf_min: float = 0.45,
) -> dict[str, Any]:
    """Compare DTW run2 source index vs kodifly pose-nearest large_frame."""
    import matplotlib.pyplot as plt

    baseline_by_src: dict[int, int | None] = {}
    for row in correspondence.get("pairs", []):
        if not row.get("matched"):
            continue
        sf = int(row["small_frame"])
        lf = int(row["large_frame"])
        baseline_by_src[sf] = lf

    agree = 0
    total = 0
    deltas: list[int] = []
    run1_indices: list[int] = []
    dtw_j: list[int] = []
    base_j: list[float] = []

    for p in dtw_pairs:
        if p.get("combined", 0.0) < conf_min:
            continue
        i = int(p["run1_index"])
        j = int(p["run2_index"])
        src1 = source_indices1[i]
        src2 = source_indices2[j]
        base_src2 = baseline_by_src.get(src1)
        run1_indices.append(i)
        dtw_j.append(j)
        if base_src2 is None:
            base_j.append(np.nan)
            continue
        base_idx = source_indices2.index(base_src2) if base_src2 in source_indices2 else np.nan
        base_j.append(base_idx)
        if isinstance(base_idx, (int, np.integer)):
            total += 1
            deltas.append(int(j) - int(base_idx))
            if int(j) == int(base_idx):
                agree += 1

    mat = np.vstack(
        [
            np.array(dtw_j, dtype=np.float64),
            np.array(base_j, dtype=np.float64),
        ]
    )
    names = ["dtw_hybrid", "kodifly_pose_nearest"]

    fig, ax = plt.subplots(figsize=(14, 3))
    im = ax.imshow(mat, aspect="auto", origin="upper", cmap="turbo")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(names)
    ax.set_xlabel("run1 DTW index")
    ax.set_title("run2 index: DTW hybrid vs kodifly pose-nearest baseline")
    plt.colorbar(im, ax=ax, label="run2 frames_used index")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    rate = agree / max(total, 1)
    return {
        "compared_pairs": total,
        "exact_index_agreement": agree,
        "agreement_rate": rate,
        "mean_index_delta": float(np.mean(deltas)) if deltas else None,
        "median_abs_index_delta": float(np.median(np.abs(deltas))) if deltas else None,
    }
