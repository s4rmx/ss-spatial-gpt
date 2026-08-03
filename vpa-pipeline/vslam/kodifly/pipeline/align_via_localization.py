#!/usr/bin/env python3
"""
Align two independently built SLAM maps using localization.

Pipeline:
  1) Build SLAM map for scan A (source) and scan B (target/reference).
  2) Localize scan A images inside scan B's map (--disable-mapping).
  3) Keep top-K localized frames above a tracking-quality threshold.
  4) For each kept frame: pose in A's map + pose in B's map (same image).
  5) Estimate Sim(3) and transform scan A into scan B's reference frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from coord_frames import to_viewer_position

try:
    import open3d as o3d
except ImportError:
    o3d = None


from slam_log import tracked_frame_ids


def load_tum_positions(path: Path) -> np.ndarray:
    poses = []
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


def load_trajectory_with_frame_ids(tum_path: Path, log_path: Path) -> dict[int, np.ndarray]:
    frame_ids = tracked_frame_ids(log_path)
    positions = load_tum_positions(tum_path)
    if len(frame_ids) != len(positions):
        raise RuntimeError(
            f"Frame ID count ({len(frame_ids)}) != TUM rows ({len(positions)}) in {tum_path}"
        )
    return {fi: positions[i] for i, fi in enumerate(frame_ids)}


def parse_localization_quality(log_path: Path) -> dict[int, int]:
    quality: dict[int, int] = {}
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        reloc_m = re.search(r"relocalization succeeded \(frame=(\d+)", line)
        if reloc_m:
            quality[int(reloc_m.group(1))] = max(quality.get(int(reloc_m.group(1)), 0), 200)
    return quality


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (src_c**2).sum() / n
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def ransac_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    thresh: float,
    iters: int = 5000,
    seed: int = 0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_count = -1
    best_inliers = None
    best_model = None

    for _ in range(iters):
        idx = rng.choice(len(src), size=3, replace=False)
        try:
            s, R, t = umeyama_sim3(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        pred = (s * (R @ src.T)).T + t
        errs = np.linalg.norm(pred - dst, axis=1)
        inliers = errs < thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_model = (s, R, t)

    if best_model is None or best_count < 3:
        raise RuntimeError("Sim(3) RANSAC failed")

    s, R, t = umeyama_sim3(src[best_inliers], dst[best_inliers])
    pred = (s * (R @ src.T)).T + t
    errs = np.linalg.norm(pred - dst, axis=1)
    inliers = errs < thresh
    rmse = float(np.sqrt(np.mean(errs[inliers] ** 2)))
    return s, R, t, inliers, rmse


def rank_by_pose_residual(
    source_poses: dict[int, np.ndarray],
    localized_poses: dict[int, np.ndarray],
    frame_ids: list[int],
) -> list[tuple[int, float]]:
    src = to_viewer_position(np.asarray([source_poses[fi] for fi in frame_ids], dtype=np.float64))
    dst = to_viewer_position(np.asarray([localized_poses[fi] for fi in frame_ids], dtype=np.float64))
    scale, R, t = umeyama_sim3(src, dst)
    pred = (scale * (R @ src.T)).T + t
    residuals = np.linalg.norm(pred - dst, axis=1)
    return sorted(zip(frame_ids, residuals.tolist()), key=lambda x: x[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--localization-dir", type=Path, required=True)
    parser.add_argument("--min-tracked-landmarks", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--max-residual-m", type=float, default=0.5)
    parser.add_argument("--ransac-thresh-m", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--aligned-pcd", type=Path, default=None)
    args = parser.parse_args()

    source_log = args.source_dir / "slam.log"
    loc_log = args.localization_dir / "localization.log"
    loc_tum = args.localization_dir / "localized_frame_trajectory.tum"
    if not loc_tum.exists():
        loc_tum = args.localization_dir / "frame_trajectory.tum"

    source_poses = load_trajectory_with_frame_ids(
        args.source_dir / "frame_trajectory.tum", source_log
    )
    localized_poses = load_trajectory_with_frame_ids(loc_tum, loc_log)
    quality = parse_localization_quality(loc_log)

    common_frames = sorted(set(source_poses) & set(localized_poses))
    if not common_frames:
        raise RuntimeError("No common localized frames between source map and localization run")

    ranked = rank_by_pose_residual(source_poses, localized_poses, common_frames)
    residual_by_frame = {fi: res for fi, res in ranked}

    pairs = []
    for fi in common_frames:
        pairs.append(
            {
                "frame": fi,
                "tracked_landmarks": quality.get(fi, 100),
                "pose_residual_m": residual_by_frame[fi],
                "source_xyz": source_poses[fi].tolist(),
                "localized_xyz": localized_poses[fi].tolist(),
            }
        )

    pairs.sort(key=lambda p: (p["pose_residual_m"], -p["tracked_landmarks"]))
    selected = [p for p in pairs if p["pose_residual_m"] <= args.max_residual_m]
    if args.min_tracked_landmarks > 0:
        selected = [p for p in selected if p["tracked_landmarks"] >= args.min_tracked_landmarks]
    if args.top_k > 0:
        selected = selected[: args.top_k]

    if len(selected) < 3:
        raise RuntimeError(
            f"Only {len(selected)} frames pass threshold (need >=3). "
            "Raise --max-residual-m or check localization coverage."
        )

    src = to_viewer_position(np.asarray([p["source_xyz"] for p in selected], dtype=np.float64))
    dst = to_viewer_position(np.asarray([p["localized_xyz"] for p in selected], dtype=np.float64))
    scale, R, t, inliers, rmse = ransac_sim3(src, dst, thresh=args.ransac_thresh_m)

    T_viewer = np.eye(4)
    T_viewer[:3, :3] = scale * R
    T_viewer[:3, 3] = t
    used = [selected[i] for i in np.where(inliers)[0]]

    result = {
        "method": "independent maps + localize source in target map + top-K pose pairs + Sim3",
        "source_dir": str(args.source_dir),
        "target_dir": str(args.target_dir),
        "localization_dir": str(args.localization_dir),
        "common_localized_frames": len(common_frames),
        "selected_frames": len(selected),
        "min_tracked_landmarks": args.min_tracked_landmarks,
        "max_residual_m": args.max_residual_m,
        "top_k": args.top_k,
        "sim3_inliers": int(inliers.sum()),
        "ransac_thresh_m": args.ransac_thresh_m,
        "rmse_inliers_m": rmse,
        "scale_source_to_target": scale,
        "rotation_source_to_target": R.tolist(),
        "translation_source_to_target_m": t.tolist(),
        "transform_4x4_source_to_target": T_viewer.tolist(),
        "note": "Transform is in exported point-cloud / viewer frame (Y,Z flipped).",
        "all_common_frames": pairs,
        "selected_frames_detail": selected,
        "sim3_inlier_frames": used,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    csv_path = args.output_csv or args.output_json.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["frame", "tracked_landmarks", "pose_residual_m", "selected", "sim3_inlier"],
        )
        w.writeheader()
        selected_ids = {p["frame"] for p in selected}
        inlier_ids = {p["frame"] for p in used}
        for p in pairs:
            w.writerow(
                {
                    "frame": p["frame"],
                    "tracked_landmarks": p["tracked_landmarks"],
                    "pose_residual_m": p["pose_residual_m"],
                    "selected": p["frame"] in selected_ids,
                    "sim3_inlier": p["frame"] in inlier_ids,
                }
            )

    if args.aligned_pcd and o3d is not None:
        src_pcd = args.source_dir / "pointcloud.ply"
        if src_pcd.exists():
            pcd = o3d.io.read_point_cloud(str(src_pcd))
            pcd.transform(T_viewer)
            o3d.io.write_point_cloud(str(args.aligned_pcd), pcd)

    print(f"Common localized frames: {len(common_frames)}")
    print(f"Selected (top-K / threshold): {len(selected)}")
    print(f"Sim(3) inliers: {int(inliers.sum())}/{len(selected)}")
    print(f"Scale (source -> target): {scale:.6f}")
    print(f"RMSE (inliers): {rmse:.4f} m")
    print(f"Saved: {args.output_json}")
    print(f"Saved: {csv_path}")
    if args.aligned_pcd and o3d is not None:
        print(f"Saved: {args.aligned_pcd}")


if __name__ == "__main__":
    main()
