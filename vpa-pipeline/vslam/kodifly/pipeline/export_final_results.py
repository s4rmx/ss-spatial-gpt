#!/usr/bin/env python3
"""Assemble the standard final export layout for a two-scan alignment run.

Output layout:
  <export_dir>/
    unaligned/          point clouds, camera sphere PLYs (native frames)
    aligned/            aligned clouds, reference run2, camera spheres, sim3.json
    frames_used/        images actually processed by SLAM (per run + index JSON)
    correspondence/     top/bottom pair images
    correspondence_pairs.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from image_sources import ensure_frame_path, is_video, prefetch_frame_paths
from slam_log import parse_frame_range_and_lost


def export_frames_used(
    run_dir: Path,
    images_dir: Path,
    out_dir: Path,
    *,
    frame_skip: int = 1,
    run_label: str,
) -> dict:
    """Copy source images that SLAM actually tracked into frames_used/<run_label>/."""
    start, end, lost = parse_frame_range_and_lost(run_dir / "slam.log")
    images_dir = images_dir.resolve()
    frame_skip = max(1, int(frame_skip))
    cache_dir = out_dir.parent / ".frame_cache" / images_dir.stem

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    copied = 0

    source_indices = [
        slam_frame_id * frame_skip
        for slam_frame_id in range(start, end + 1)
        if slam_frame_id not in lost
    ]
    if source_indices and is_video(images_dir):
        prefetch_frame_paths(images_dir, source_indices, cache_dir)

    for slam_frame_id in range(start, end + 1):
        if slam_frame_id in lost:
            continue
        source_index = slam_frame_id * frame_skip
        try:
            src = ensure_frame_path(images_dir, source_index, cache_dir)
        except (IndexError, RuntimeError):
            continue
        dst_name = f"slam_{slam_frame_id:04d}__{src.name}"
        shutil.copy2(src, out_dir / dst_name)
        rows.append(
            {
                "slam_frame": slam_frame_id,
                "source_index": source_index,
                "source_filename": src.name,
                "exported_as": dst_name,
            }
        )
        copied += 1

    index = {
        "run_label": run_label,
        "run_dir": str(run_dir.resolve()),
        "images_dir": str(images_dir.resolve()),
        "images_kind": "video" if is_video(images_dir) else "directory",
        "frame_skip": frame_skip,
        "slam_frame_range": [start, end],
        "num_tracked_frames": copied,
        "frames": rows,
    }
    (out_dir / "frames_index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Copied {copied} SLAM frames -> {out_dir}")
    return index


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def ensure_combined_aligned_ply(
    small_run_dir: Path,
    large_run_dir: Path,
    combined_src: Path,
    aligned_src: Path,
) -> None:
    """Create merged run1-aligned + run2 cloud if visualize_maps was not run."""
    if combined_src.exists():
        return
    if not aligned_src.exists():
        raise FileNotFoundError(f"Aligned point cloud not found: {aligned_src}")
    run2_ply = large_run_dir / "pointcloud.ply"
    if not run2_ply.exists():
        raise FileNotFoundError(f"Reference point cloud not found: {run2_ply}")

    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit("open3d is required to build combined aligned PLY") from exc

    run1_aligned = o3d.io.read_point_cloud(str(aligned_src))
    run2_ref = o3d.io.read_point_cloud(str(run2_ply))
    combined = run1_aligned + run2_ref
    combined_src.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(combined_src), combined)
    print(f"Built combined aligned PLY: {combined_src}")


def export_cloudcompare_assets(
    export_dir: Path,
    small_run_dir: Path,
    large_run_dir: Path,
    sim3_json: Path,
) -> None:
    pipeline_dir = Path(__file__).resolve().parent
    spheres_script = pipeline_dir / "export_camera_spheres.py"

    def ensure_spheres(tum: Path, out: Path, color: list[float], sim3: Path | None = None) -> None:
        if out.exists():
            return
        if not tum.exists() or not spheres_script.exists():
            return
        cmd = [
            "python3",
            str(spheres_script),
            "--tum",
            str(tum),
            "-o",
            str(out),
            "--color",
            str(color[0]),
            str(color[1]),
            str(color[2]),
        ]
        if sim3 is not None:
            cmd += ["--sim3-json", str(sim3)]
        subprocess.run(cmd, check=True)

    ensure_spheres(
        small_run_dir / "frame_trajectory.tum",
        small_run_dir / "camera_frames_spheres.ply",
        [0.6, 0.2, 0.9],
    )
    ensure_spheres(
        large_run_dir / "frame_trajectory.tum",
        large_run_dir / "camera_frames_spheres.ply",
        [1.0, 0.0, 0.0],
    )
    ensure_spheres(
        small_run_dir / "frame_trajectory.tum",
        small_run_dir / "camera_frames_aligned_spheres.ply",
        [0.6, 0.2, 0.9],
        sim3_json,
    )

    unaligned = export_dir / "unaligned"
    aligned = export_dir / "aligned"

    mapping = [
        (small_run_dir / "pointcloud.ply", unaligned / "run1_pointcloud.ply"),
        (small_run_dir / "pointcloud.pcd", unaligned / "run1_pointcloud.pcd"),
        (large_run_dir / "pointcloud.ply", unaligned / "run2_pointcloud.ply"),
        (large_run_dir / "pointcloud.pcd", unaligned / "run2_pointcloud.pcd"),
        (small_run_dir / "camera_frames_spheres.ply", unaligned / "run1_cameras_spheres.ply"),
        (large_run_dir / "camera_frames_spheres.ply", unaligned / "run2_cameras_spheres.ply"),
    ]

    small_name = small_run_dir.name
    large_name = large_run_dir.name
    aligned_src = small_run_dir.parent / f"{small_name}_aligned_to_{large_name}.ply"
    combined_src = small_run_dir.parent / f"{small_name}_aligned_with_{large_name}.ply"
    ensure_combined_aligned_ply(small_run_dir, large_run_dir, combined_src, aligned_src)

    mapping += [
        (aligned_src, aligned / "run1_aligned_pointcloud.ply"),
        (combined_src, aligned / "run1_aligned_with_run2.ply"),
        (large_run_dir / "pointcloud.ply", aligned / "run2_pointcloud.ply"),
        (large_run_dir / "pointcloud.pcd", aligned / "run2_pointcloud.pcd"),
        (small_run_dir / "camera_frames_aligned_spheres.ply", aligned / "run1_cameras_aligned_spheres.ply"),
        (large_run_dir / "camera_frames_spheres.ply", aligned / "run2_cameras_spheres.ply"),
        (sim3_json, aligned / "sim3.json"),
    ]

    missing = []
    for src, dst in mapping:
        if not copy_if_exists(src, dst):
            missing.append(str(src))
    if missing:
        raise FileNotFoundError("Missing export inputs:\n  " + "\n  ".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--small-run-dir", type=Path, required=True)
    parser.add_argument("--large-run-dir", type=Path, required=True)
    parser.add_argument("--sim3-json", type=Path, required=True)
    parser.add_argument("--small-images", type=Path, required=True)
    parser.add_argument("--large-images", type=Path, required=True)
    parser.add_argument("--max-distance-m", type=float, default=0.35)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--skip-correspondences", action="store_true")
    parser.add_argument("--skip-frames-used", action="store_true")
    args = parser.parse_args()

    pipeline_dir = Path(__file__).resolve().parent
    corr_script = pipeline_dir / "make_top_bottom_correspondences.py"

    args.export_dir.mkdir(parents=True, exist_ok=True)
    export_cloudcompare_assets(
        args.export_dir,
        args.small_run_dir.resolve(),
        args.large_run_dir.resolve(),
        args.sim3_json.resolve(),
    )

    frames_used_meta: dict = {}
    if not args.skip_frames_used:
        frames_root = args.export_dir / "frames_used"
        t0 = time.perf_counter()
        frames_used_meta["run1"] = export_frames_used(
            args.small_run_dir.resolve(),
            args.small_images.resolve(),
            frames_root / "run1",
            frame_skip=args.frame_skip,
            run_label="run1",
        )
        frames_used_meta["run2"] = export_frames_used(
            args.large_run_dir.resolve(),
            args.large_images.resolve(),
            frames_root / "run2",
            frame_skip=args.frame_skip,
            run_label="run2",
        )
        print(f"  frames_used export: {time.perf_counter() - t0:.1f}s")

    if not args.skip_correspondences:
        corr_dir = args.export_dir / "correspondence"
        json_path = args.export_dir / "correspondence_pairs.json"
        t0 = time.perf_counter()
        subprocess.run(
            [
                "python3",
                str(corr_script),
                "--small-images",
                str(args.small_images),
                "--large-images",
                str(args.large_images),
                "--small-run-dir",
                str(args.small_run_dir),
                "--large-run-dir",
                str(args.large_run_dir),
                "--sim3-json",
                str(args.sim3_json),
                "--max-distance-m",
                str(args.max_distance_m),
                "--frame-skip",
                str(args.frame_skip),
                "--output-dir",
                str(corr_dir),
                "--json-output",
                str(json_path),
            ],
            check=True,
        )
        print(f"  correspondence export: {time.perf_counter() - t0:.1f}s")

    manifest = {
        "export_dir": str(args.export_dir.resolve()),
        "small_run_dir": str(args.small_run_dir.resolve()),
        "large_run_dir": str(args.large_run_dir.resolve()),
        "sim3_json": str(args.sim3_json.resolve()),
        "small_images": str(args.small_images.resolve()),
        "large_images": str(args.large_images.resolve()),
        "frame_skip": args.frame_skip,
        "frames_used": frames_used_meta,
        "layout": {
            "unaligned": "native-frame point clouds and camera sphere PLYs",
            "aligned": "run1 aligned into run2 frame plus reference run2 and sim3.json",
            "frames_used": "SLAM-tracked source images per run (see frames_index.json in each)",
            "correspondence": "top/bottom image pairs (small over large)",
            "correspondence_pairs.json": "pair index with frame ids and distances",
        },
    }
    (args.export_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Final export ready: {args.export_dir}")


if __name__ == "__main__":
    main()
