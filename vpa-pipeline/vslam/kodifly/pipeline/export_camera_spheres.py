#!/usr/bin/env python3
"""Export camera poses from a TUM trajectory as colored sphere meshes (PLY).

CloudCompare and most viewers can open the resulting mesh PLY directly.
Positions are transformed into the same viewer frame as export_map.py landmarks
by default, so they align with pointcloud.ply.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coord_frames import to_viewer_position

try:
    import open3d as o3d
except ImportError as exc:
    raise SystemExit("open3d is required: pip install open3d") from exc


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
        raise RuntimeError(f"No poses found in {path}")
    return np.asarray(poses, dtype=np.float64)


def apply_sim3(positions: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    T = np.asarray(transform_4x4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    return (R @ positions.T).T + t


def make_spheres_mesh(
    positions: np.ndarray,
    color: np.ndarray,
    radius: float,
    resolution: int = 8,
) -> o3d.geometry.TriangleMesh:
    merged = o3d.geometry.TriangleMesh()
    color = np.asarray(color, dtype=np.float64).reshape(3)
    for p in positions:
        sphere = o3d.geometry.TriangleMesh.create_sphere(
            radius=radius, resolution=resolution
        )
        sphere.compute_vertex_normals()
        sphere.paint_uniform_color(color.tolist())
        sphere.translate(p.tolist())
        merged += sphere
    merged.compute_vertex_normals()
    return merged


def auto_radius(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.05
    extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    return max(0.02, min(0.15, extent * 0.01))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tum", type=Path, required=True, help="TUM trajectory file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output PLY path")
    parser.add_argument(
        "--color",
        type=float,
        nargs=3,
        default=[0.6, 0.2, 0.9],
        metavar=("R", "G", "B"),
        help="RGB color in [0, 1] (default: purple)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Sphere radius in map units (default: auto from trajectory extent)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=8,
        help="Sphere mesh resolution (default: 8)",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=1,
        help="Keep every Nth pose (default: 1 = all)",
    )
    parser.add_argument(
        "--viewer-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply viewer Y/Z flip to match pointcloud.ply (default: on)",
    )
    parser.add_argument(
        "--sim3-json",
        type=Path,
        default=None,
        help="Optional Sim(3) JSON to transform poses before export",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Write ASCII PLY instead of binary (default: binary)",
    )
    args = parser.parse_args()

    positions = load_tum_positions(args.tum)
    if args.subsample > 1:
        positions = positions[:: args.subsample]

    if args.viewer_frame:
        positions = to_viewer_position(positions)

    if args.sim3_json is not None:
        data = json.loads(args.sim3_json.read_text(encoding="utf-8"))
        T = np.asarray(data["transform_4x4_source_to_target"], dtype=np.float64)
        positions = apply_sim3(positions, T)

    radius = args.radius if args.radius is not None else auto_radius(positions)
    mesh = make_spheres_mesh(
        positions,
        color=np.asarray(args.color, dtype=np.float64),
        radius=radius,
        resolution=args.resolution,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(
        str(args.output),
        mesh,
        write_ascii=bool(args.ascii),
    )
    if not ok:
        raise RuntimeError(f"Failed to write {args.output}")

    print(
        f"Wrote {len(positions)} camera spheres -> {args.output} "
        f"(radius={radius:.4f}, faces={len(mesh.triangles)})"
    )


if __name__ == "__main__":
    main()
