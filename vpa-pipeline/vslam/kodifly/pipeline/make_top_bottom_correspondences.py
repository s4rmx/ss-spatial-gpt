#!/usr/bin/env python3
"""Create top/bottom image pairs: small scan frame vs nearest large scan frame.

Each small-scan frame is matched independently to the closest large-scan frame
by aligned pose distance. The same large-scan image may appear in many pairs
(duplicate matches are allowed). Use --unique-matches to force one-to-one pairing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from coord_frames import to_viewer_position
from image_sources import ensure_frame_path, prefetch_frame_paths
from slam_log import tracked_frame_ids


def list_images(img_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])
    if not imgs:
        raise RuntimeError(f"No images found in {img_dir}")
    return imgs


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


def load_pose_map(run_dir: Path) -> dict[int, np.ndarray]:
    frame_ids = tracked_frame_ids(run_dir / "slam.log")
    poses = load_tum_positions(run_dir / "frame_trajectory.tum")
    if len(frame_ids) != len(poses):
        raise RuntimeError(
            f"Pose/frame mismatch in {run_dir}: {len(frame_ids)} frame IDs vs {len(poses)} poses"
        )
    pose_map = {fi: poses[idx] for idx, fi in enumerate(frame_ids)}
    # Use exported-map / viewer frame for consistency with Sim(3).
    pose_map = {fi: to_viewer_position(pos) for fi, pos in pose_map.items()}
    return pose_map


def load_sim3(path: Path) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(data["transform_4x4_source_to_target"], dtype=np.float64)


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def stack_top_bottom(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    w = max(top.shape[1], bottom.shape[1])
    if top.shape[1] != w:
        top = cv2.resize(top, (w, int(top.shape[0] * w / top.shape[1])), interpolation=cv2.INTER_AREA)
    if bottom.shape[1] != w:
        bottom = cv2.resize(bottom, (w, int(bottom.shape[0] * w / bottom.shape[1])), interpolation=cv2.INTER_AREA)
    return np.vstack([top, bottom])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-images", type=Path, required=True)
    parser.add_argument("--large-images", type=Path, required=True)
    parser.add_argument("--small-run-dir", type=Path, required=True)
    parser.add_argument("--large-run-dir", type=Path, required=True)
    parser.add_argument("--sim3-json", type=Path, required=True, help="small->large Sim(3)")
    parser.add_argument("--max-distance-m", type=float, default=0.75)
    parser.add_argument(
        "--unique-matches",
        action="store_true",
        help="Assign each large-scan frame to at most one small-scan frame (default: duplicates allowed)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Pairs JSON path (default: <output-dir>/../correspondence_pairs.json)",
    )
    parser.add_argument("--frame-skip", type=int, default=1)
    args = parser.parse_args()

    small_imgs_path = args.small_images.resolve()
    large_imgs_path = args.large_images.resolve()
    frame_skip = max(1, int(args.frame_skip))
    cache_root = args.output_dir.parent / ".frame_cache"

    def read_frame(source: Path, source_index: int) -> np.ndarray | None:
        try:
            path = ensure_frame_path(source, source_index, cache_root / source.stem)
        except (IndexError, RuntimeError):
            return None
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return img

    def slam_to_source(slam_id: int) -> int:
        return int(slam_id) * frame_skip

    small_pose = load_pose_map(args.small_run_dir)
    large_pose = load_pose_map(args.large_run_dir)
    T = load_sim3(args.sim3_json)
    small_slam_ids = sorted(small_pose.keys())
    large_ids = sorted(large_pose.keys())

    small_indices = [slam_to_source(i) for i in small_slam_ids]
    large_indices = [slam_to_source(i) for i in large_ids]
    prefetch_frame_paths(
        small_imgs_path, small_indices, cache_root / small_imgs_path.stem
    )
    prefetch_frame_paths(
        large_imgs_path, large_indices, cache_root / large_imgs_path.stem
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    large_xyz = np.asarray([large_pose[i] for i in large_ids], dtype=np.float64)

    written = 0
    black_cache: dict[tuple[int, int], np.ndarray] = {}
    large_use_count: dict[int, int] = {}
    rows: list[dict] = []

    # Optional one-to-one: greedy assign closest pairs first (off by default).
    pending_small: list[tuple[int, int, float]] = []
    if args.unique_matches:
        for slam_id in small_slam_ids:
            s_xyz = small_pose[slam_id]
            s_xyz_aligned = (T[:3, :3] @ s_xyz) + T[:3, 3]
            dists = np.linalg.norm(large_xyz - s_xyz_aligned.reshape(1, 3), axis=1)
            best_k = int(np.argmin(dists))
            pending_small.append((slam_id, int(large_ids[best_k]), float(dists[best_k])))
        pending_small.sort(key=lambda x: x[2])
        unique_assign: dict[int, tuple[int, float]] = {}
        used_large: set[int] = set()
        for slam_id, large_slam, dist in pending_small:
            if large_slam in used_large:
                continue
            unique_assign[slam_id] = (large_slam, dist)
            used_large.add(large_slam)
    else:
        unique_assign = {}

    for slam_id in small_slam_ids:
        src_small = slam_to_source(slam_id)
        top = read_frame(small_imgs_path, src_small)
        if top is None:
            continue

        best_large_slam = -1
        best_dist = float("inf")

        if slam_id in unique_assign:
            best_large_slam, best_dist = unique_assign[slam_id]
        else:
            s_xyz = small_pose[slam_id]
            s_xyz_aligned = (T[:3, :3] @ s_xyz) + T[:3, 3]
            dists = np.linalg.norm(large_xyz - s_xyz_aligned.reshape(1, 3), axis=1)
            best_k = int(np.argmin(dists))
            best_dist = float(dists[best_k])
            best_large_slam = int(large_ids[best_k])

        top_lbl = put_label(top, f"SMALL slam={slam_id} src={src_small}")

        matched = (
            np.isfinite(best_dist)
            and best_dist <= args.max_distance_m
            and best_large_slam in large_pose
        )

        if matched:
            src_large = slam_to_source(best_large_slam)
            large_use_count[best_large_slam] = large_use_count.get(best_large_slam, 0) + 1
            reuse_n = large_use_count[best_large_slam]
            bottom = read_frame(large_imgs_path, src_large)
            if bottom is None:
                bottom = np.zeros_like(top)
                dist_txt = "image read failed"
            else:
                dup_txt = f", reuse #{reuse_n}" if reuse_n > 1 else ""
                dist_txt = f"dist={best_dist:.2f}m{dup_txt}"
            bottom_lbl = put_label(
                bottom, f"LARGE slam={best_large_slam} src={src_large} ({dist_txt})"
            )
            rows.append(
                {
                    "small_frame": src_small,
                    "large_frame": src_large,
                    "small_slam_frame": slam_id,
                    "large_slam_frame": best_large_slam,
                    "distance_m": round(best_dist, 4),
                    "large_reuse_count": reuse_n,
                    "matched": True,
                }
            )
        else:
            key = (top.shape[0], top.shape[1])
            if key not in black_cache:
                black_cache[key] = np.zeros((top.shape[0], top.shape[1], 3), dtype=np.uint8)
            reason = f">{args.max_distance_m:.2f}m"
            bottom_lbl = put_label(black_cache[key], f"LARGE: no close match ({reason})")
            rows.append(
                {
                    "small_frame": src_small,
                    "large_frame": "",
                    "small_slam_frame": slam_id,
                    "large_slam_frame": "",
                    "distance_m": "",
                    "large_reuse_count": "",
                    "matched": False,
                }
            )

        pair = stack_top_bottom(top_lbl, bottom_lbl)
        out_path = args.output_dir / f"pair_{slam_id:04d}.jpg"
        cv2.imwrite(str(out_path), pair)
        written += 1

    csv_path = args.output_dir / "correspondences.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "small_frame",
                "large_frame",
                "small_slam_frame",
                "large_slam_frame",
                "distance_m",
                "large_reuse_count",
                "matched",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    json_path = args.output_dir.parent / "correspondence_pairs.json"
    if args.json_output is not None:
        json_path = args.json_output
    json_path.write_text(
        json.dumps(
            {
                "small_images": str(args.small_images.resolve()),
                "large_images": str(args.large_images.resolve()),
                "small_run_dir": str(args.small_run_dir.resolve()),
                "large_run_dir": str(args.large_run_dir.resolve()),
                "sim3_json": str(args.sim3_json.resolve()),
                "max_distance_m": args.max_distance_m,
                "unique_matches": args.unique_matches,
                "num_pairs": written,
                "num_matched": sum(1 for r in rows if r["matched"]),
                "pairs": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    dup_large = sum(1 for c in large_use_count.values() if c > 1)
    print(f"Wrote {written} top/bottom pairs to: {args.output_dir}")
    print(f"Wrote index: {csv_path}")
    print(f"Wrote pairs JSON: {json_path}")
    print("Duplicate large-frame matches: allowed (default)")
    if dup_large:
        print(f"Large frames reused in multiple pairs: {dup_large}")
    print("Top image: small scan frame")
    print("Bottom image: nearest large scan frame, or black if too far")


if __name__ == "__main__":
    main()
