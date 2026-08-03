"""Attach camera trajectory metadata to matched pairs."""

from __future__ import annotations

from typing import Any

import numpy as np

from vpa_ai.models.matched_pair import MatchedPairWithTrajectory


def _cumulative_path_length(poses: np.ndarray, indices: list[int]) -> dict[int, float]:
    """Arc length along run1 trajectory up to each index in indices."""
    diffs = np.linalg.norm(np.diff(poses, axis=0), axis=1)
    prefix = np.concatenate([[0.0], np.cumsum(diffs)])
    return {int(i): float(prefix[i]) for i in indices}


def enrich_pairs(
    pairs: list[dict[str, Any]],
    bundle: dict[str, Any],
    conf_min: float,
) -> list[MatchedPairWithTrajectory]:
    poses1 = np.asarray(bundle["poses1_aligned"], dtype=np.float64)
    poses2 = np.asarray(bundle["poses2_viewer"], dtype=np.float64)

    confident = [p for p in pairs if float(p.get("combined", 0.0)) >= conf_min]
    confident.sort(key=lambda p: int(p["run1_index"]))
    if not confident:
        return []

    run1_indices = [int(p["run1_index"]) for p in confident]
    i_min, i_max = min(run1_indices), max(run1_indices)
    dist_map = _cumulative_path_length(poses1, run1_indices)

    out: list[MatchedPairWithTrajectory] = []
    for seq, p in enumerate(confident):
        i = int(p["run1_index"])
        j = int(p["run2_index"])
        p1 = poses1[i]
        p2 = poses2[j]
        station = ((p1 + p2) * 0.5).tolist()
        walk_frac = (i - i_min) / max(i_max - i_min, 1)
        known = {
            "pair_id", "run1_index", "run2_index", "run1_source_index", "run2_source_index",
            "run1_slam_frame", "run2_slam_frame", "vpr_cosim", "combined", "pose_dist_units",
            "pose_ratio", "pose_run1_xyz", "pose_run2_xyz", "pose_station_xyz", "pose_xy",
            "walk_fraction", "path_distance_run1", "extra",
        }
        extra = {k: v for k, v in p.items() if k not in known}
        out.append(
            MatchedPairWithTrajectory(
                pair_id=f"m-{i:05d}",
                run1_index=i,
                run2_index=j,
                run1_source_index=p.get("run1_source_index"),
                run2_source_index=p.get("run2_source_index"),
                run1_slam_frame=p.get("run1_slam_frame"),
                run2_slam_frame=p.get("run2_slam_frame"),
                vpr_cosim=float(p.get("vpr_cosim", 0.0)),
                combined=float(p.get("combined", 0.0)),
                pose_dist_units=p.get("pose_dist_units"),
                pose_ratio=p.get("pose_ratio"),
                pose_run1_xyz=p1.tolist(),
                pose_run2_xyz=p2.tolist(),
                pose_station_xyz=station,
                pose_xy=[float(station[0]), float(station[1])],
                walk_fraction=float(walk_frac),
                path_distance_run1=dist_map.get(i, 0.0),
                extra=extra,
            )
        )
    return out


def pairs_to_json(pairs: list[MatchedPairWithTrajectory]) -> list[dict[str, Any]]:
    return [p.model_dump() for p in pairs]
