"""
Sample X frames evenly along the camera trajectory for scene understanding.

Uses the StellaVSLAM pose output to pick frames that maximise site coverage,
spacing stations evenly by path distance rather than by frame index.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SampledStation:
    station_id: str
    frame_name: str
    frame_path: Path
    frame_index: int
    pose_xyz: tuple[float, float, float]
    walk_fraction: float       # 0.0 = start, 1.0 = end of trajectory
    path_distance: float       # cumulative path length to this station


def sample_trajectory(
    trajectory: dict[str, Any],
    frames_dir: Path,
    *,
    n_stations: int = 20,
) -> list[SampledStation]:
    """
    Pick n_stations evenly spaced along the camera path.

    Falls back to uniform index sampling if trajectory is synthetic or sparse.
    """
    poses = trajectory.get("poses") or {}
    if not poses:
        logger.warning("Empty trajectory — falling back to index-based sampling")
        return _index_based_sample(frames_dir, n_stations)

    # Build ordered list of (name, x, y, z) by frame_index
    ordered = sorted(
        ((name, p["x"], p["y"], p["z"], p.get("frame_index", 0)) for name, p in poses.items()),
        key=lambda row: row[4],
    )

    if len(ordered) < 2:
        return _index_based_sample(frames_dir, n_stations)

    # Compute cumulative path length
    cum_dists = [0.0]
    for i in range(1, len(ordered)):
        dx = ordered[i][1] - ordered[i - 1][1]
        dy = ordered[i][2] - ordered[i - 1][2]
        dz = ordered[i][3] - ordered[i - 1][3]
        cum_dists.append(cum_dists[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))

    total_dist = cum_dists[-1]
    if total_dist < 1e-6:
        logger.warning("Zero path length in trajectory — using index sampling")
        return _index_based_sample(frames_dir, n_stations)

    # Target distances evenly spaced
    target_dists = np.linspace(0, total_dist, n_stations).tolist()
    cum_arr = np.array(cum_dists)

    stations: list[SampledStation] = []
    seen_names: set[str] = set()

    for ti, target in enumerate(target_dists):
        idx = int(np.argmin(np.abs(cum_arr - target)))
        name, x, y, z, fi = ordered[idx]
        if name in seen_names:
            continue
        seen_names.add(name)
        fp = frames_dir / name
        if not fp.exists():
            # Try parent directory (frames might be symlinked)
            fp = next(frames_dir.rglob(name), fp)

        stations.append(SampledStation(
            station_id=f"station_{ti + 1:03d}",
            frame_name=name,
            frame_path=fp,
            frame_index=int(fi),
            pose_xyz=(x, y, z),
            walk_fraction=cum_dists[idx] / total_dist,
            path_distance=cum_dists[idx],
        ))

    logger.info(
        "Sampled %d/%d stations along trajectory (total path=%.2f)",
        len(stations), n_stations, total_dist,
    )
    return stations


def _index_based_sample(frames_dir: Path, n: int) -> list[SampledStation]:
    """Fallback: pick n frames evenly by index."""
    paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not paths:
        for suffix in ("*.png", "*.jpeg", "*.webp"):
            paths = sorted(frames_dir.glob(suffix))
            if paths:
                break
    if not paths:
        return []

    indices = [int(i * (len(paths) - 1) / max(1, n - 1)) for i in range(n)]
    stations: list[SampledStation] = []
    for si, fi in enumerate(indices):
        fp = paths[fi]
        frac = si / max(1, n - 1)
        stations.append(SampledStation(
            station_id=f"station_{si + 1:03d}",
            frame_name=fp.name,
            frame_path=fp,
            frame_index=fi,
            pose_xyz=(frac * 10.0, 0.0, 0.0),
            walk_fraction=frac,
            path_distance=frac * 10.0,
        ))
    return stations
