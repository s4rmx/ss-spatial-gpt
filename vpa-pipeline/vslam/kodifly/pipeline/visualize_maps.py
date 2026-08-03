#!/usr/bin/env python3
"""Visualize unaligned and Sim(3)-aligned SLAM maps side by side (sequential windows)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError as exc:
    raise SystemExit("open3d is required: pip install open3d") from exc

from paths import output_root as resolve_output_root
RUN1_COLOR = np.array([0.1, 0.45, 1.0])   # blue
RUN2_COLOR = np.array([1.0, 0.45, 0.05])  # orange
RUN1_CAMERA_COLOR = np.array([0.60, 0.20, 0.90])  # purple
RUN2_CAMERA_COLOR = np.array([1.00, 0.00, 0.00])  # red


def load_pcd(path: Path) -> o3d.geometry.PointCloud:
    if not path.exists():
        raise FileNotFoundError(path)
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise RuntimeError(f"Empty point cloud: {path}")
    return pcd


def colorize(pcd: o3d.geometry.PointCloud, color: np.ndarray) -> o3d.geometry.PointCloud:
    colored = o3d.geometry.PointCloud(pcd)
    colored.paint_uniform_color(color.tolist())
    return colored


from coord_frames import sim3_for_exported_maps, to_viewer_position


def load_sim3(json_path: Path) -> np.ndarray:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    T = np.asarray(data["transform_4x4_source_to_target"], dtype=np.float64)
    if "note" not in data:
        T = sim3_for_exported_maps(T)
    return T


def make_coordinate_frame(size: float = 0.5) -> o3d.geometry.TriangleMesh:
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


def load_tum_positions(path: Path) -> np.ndarray:
    if not path.exists():
        return np.empty((0, 3), dtype=np.float64)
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
        return np.empty((0, 3), dtype=np.float64)
    return to_viewer_position(np.asarray(poses, dtype=np.float64))


def make_trajectory_lineset(points: np.ndarray, color: np.ndarray) -> o3d.geometry.LineSet | None:
    if len(points) < 2:
        return None
    lines = np.column_stack([np.arange(len(points) - 1), np.arange(1, len(points))])
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    colors = np.tile(color.reshape(1, 3), (len(lines), 1))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    return line_set


def make_camera_spheres(
    points: np.ndarray,
    color: np.ndarray,
    radius: float = 0.05,
) -> o3d.geometry.TriangleMesh | None:
    if len(points) == 0:
        return None
    merged = o3d.geometry.TriangleMesh()
    for p in points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.compute_vertex_normals()
        sphere.paint_uniform_color(color.tolist())
        sphere.translate(p.tolist())
        merged += sphere
    return merged


def draw_scene(
    geometries: list,
    title: str,
    save_path: Path | None = None,
) -> None:
    if save_path is not None:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=title, width=1280, height=720, visible=False)
        for g in geometries:
            vis.add_geometry(g)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(save_path), do_render=True)
        vis.destroy_window()
        print(f"Saved screenshot: {save_path}")
        return

    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1280,
        height=720,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site-runs",
        "--output-root",
        type=Path,
        default=None,
        dest="site_runs",
        help="Directory containing SLAM run outputs (default: OUTPUT_ROOT or dataset/site_runs)",
    )
    parser.add_argument("--run1", default="run1")
    parser.add_argument("--run2", default="run2")
    parser.add_argument(
        "--sim3",
        type=Path,
        default=None,
        help="Sim(3) JSON (default: <run1>_to_<run2>_sim3.json)",
    )
    parser.add_argument("--unaligned-only", action="store_true")
    parser.add_argument("--aligned-only", action="store_true")
    parser.add_argument("--save-screenshots", action="store_true")
    parser.add_argument("--save-ply", action="store_true")
    parser.add_argument("--show-axes", action="store_true")
    args = parser.parse_args()

    base = resolve_output_root(args.site_runs)
    run1_dir = base / args.run1
    run2_dir = base / args.run2
    sim3_path = args.sim3 or base / f"{args.run1}_to_{args.run2}_sim3.json"

    run1_pcd = load_pcd(run1_dir / "pointcloud.ply")
    run2_pcd = load_pcd(run2_dir / "pointcloud.ply")
    run1_traj = load_tum_positions(run1_dir / "frame_trajectory.tum")
    run2_traj = load_tum_positions(run2_dir / "frame_trajectory.tum")

    run1_vis = colorize(run1_pcd, RUN1_COLOR)
    run2_vis = colorize(run2_pcd, RUN2_COLOR)

    show_unaligned = not args.aligned_only
    show_aligned = not args.unaligned_only

    if show_unaligned:
        geoms = [run1_vis, run2_vis]
        run1_line = make_trajectory_lineset(run1_traj, RUN1_COLOR)
        run2_line = make_trajectory_lineset(run2_traj, RUN2_COLOR)
        run1_cam = make_camera_spheres(run1_traj, RUN1_CAMERA_COLOR)
        run2_cam = make_camera_spheres(run2_traj, RUN2_CAMERA_COLOR)
        for g in (run1_line, run2_line, run1_cam, run2_cam):
            if g is not None:
                geoms.append(g)
        if args.show_axes:
            geoms.append(make_coordinate_frame())
        save = base / "viz_unaligned.png" if args.save_screenshots else None
        print("Opening UNALIGNED view (blue=run1, orange=run2, native SLAM frames)...")
        draw_scene(geoms, f"Unaligned: {args.run1} + {args.run2}", save)

    if show_aligned:
        if not sim3_path.exists():
            raise FileNotFoundError(f"Sim(3) transform not found: {sim3_path}")

        T = load_sim3(sim3_path)
        run1_aligned = colorize(run1_pcd, RUN1_COLOR)
        run1_aligned.transform(T)
        run2_ref = colorize(run2_pcd, RUN2_COLOR)
        run1_traj_aligned = ((T[:3, :3] @ run1_traj.T).T + T[:3, 3]) if len(run1_traj) else run1_traj

        geoms = [run1_aligned, run2_ref]
        run1_line = make_trajectory_lineset(run1_traj_aligned, RUN1_COLOR)
        run2_line = make_trajectory_lineset(run2_traj, RUN2_COLOR)
        run1_cam = make_camera_spheres(run1_traj_aligned, RUN1_CAMERA_COLOR)
        run2_cam = make_camera_spheres(run2_traj, RUN2_CAMERA_COLOR)
        for g in (run1_line, run2_line, run1_cam, run2_cam):
            if g is not None:
                geoms.append(g)
        if args.show_axes:
            geoms.append(make_coordinate_frame())

        if args.save_ply:
            combined = run1_aligned + run2_ref
            out_ply = base / f"{args.run1}_aligned_with_{args.run2}.ply"
            o3d.io.write_point_cloud(str(out_ply), combined)
            print(f"Saved combined aligned PLY: {out_ply}")

            aligned_only = base / f"{args.run1}_aligned_to_{args.run2}.ply"
            o3d.io.write_point_cloud(str(aligned_only), run1_aligned)
            print(f"Saved aligned run1 PLY: {aligned_only}")

        save = base / "viz_aligned.png" if args.save_screenshots else None
        print("Opening ALIGNED view (run1 warped into run2 frame)...")
        draw_scene(geoms, f"Aligned: {args.run1} -> {args.run2}", save)


if __name__ == "__main__":
    main()
