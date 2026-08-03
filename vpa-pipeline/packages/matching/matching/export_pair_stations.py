"""Export grey sphere mesh for matched-pair station trajectory (CloudCompare)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STATION_PLY_NAME = "matched_pair_station_trajectory.ply"
DEFAULT_GREY = (160 / 255.0, 160 / 255.0, 160 / 255.0)


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit("open3d is required: pip install open3d") from exc
    return o3d


def auto_sphere_radius(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.05
    extent = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    return max(0.02, min(0.15, extent * 0.01))


def make_spheres_mesh(
    positions: np.ndarray,
    color: tuple[float, float, float],
    radius: float,
    resolution: int = 8,
):
    o3d = _open3d()
    merged = o3d.geometry.TriangleMesh()
    for p in positions:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
        sphere.compute_vertex_normals()
        sphere.paint_uniform_color(list(color))
        sphere.translate(p.tolist())
        merged += sphere
    merged.compute_vertex_normals()
    return merged


def load_station_positions(enriched_path: Path) -> tuple[np.ndarray, list[str]]:
    rows = json.loads(enriched_path.read_text(encoding="utf-8"))
    if not rows:
        raise RuntimeError(f"No pairs in {enriched_path}")
    rows.sort(key=lambda r: int(r["run1_index"]))
    positions = []
    pair_ids = []
    for row in rows:
        xyz = row.get("pose_station_xyz")
        if xyz is None:
            p1 = np.asarray(row["pose_run1_xyz"], dtype=np.float64)
            p2 = np.asarray(row["pose_run2_xyz"], dtype=np.float64)
            xyz = ((p1 + p2) * 0.5).tolist()
        positions.append(xyz)
        pair_ids.append(str(row.get("pair_id", "")))
    return np.asarray(positions, dtype=np.float64), pair_ids


def export_station_spheres_ply(
    positions: np.ndarray,
    out_path: Path,
    *,
    color: tuple[float, float, float] = DEFAULT_GREY,
    radius: float | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(positions) == 0:
        raise RuntimeError("No station positions to export")
    r = radius if radius is not None else auto_sphere_radius(positions)
    mesh = make_spheres_mesh(positions, color, r)
    _open3d().io.write_triangle_mesh(str(out_path), mesh, write_ascii=False)
    return out_path


def export_pair_stations(run_dir: Path, *, out_path: Path | None = None) -> Path:
    run_dir = run_dir.resolve()
    enriched_path = run_dir / "step3_aligned_pairs_enriched.json"
    if not enriched_path.exists():
        raise FileNotFoundError(
            f"Missing {enriched_path}. Run enrich first (vpa-ai enrich or E2E --from-stage enrich)."
        )
    out = out_path or (run_dir / "figures" / STATION_PLY_NAME)
    positions, pair_ids = load_station_positions(enriched_path)
    export_station_spheres_ply(positions, out)
    print(f"Matched-pair stations: {len(pair_ids)} spheres -> {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory containing step3_aligned_pairs_enriched.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=f"Output PLY (default: {{run-dir}}/figures/{STATION_PLY_NAME})",
    )
    args = parser.parse_args(argv)
    export_pair_stations(args.run_dir, out_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
