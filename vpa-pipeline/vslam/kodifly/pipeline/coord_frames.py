"""Coordinate conventions for stella_vslam exports and alignment."""

from __future__ import annotations

import numpy as np

# Matches export_map.py / stella viewer (flip Y and Z).
VIEWER_ALIGN = np.diag([1.0, -1.0, -1.0, 1.0])


def to_viewer_position(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim == 1:
        return (VIEWER_ALIGN @ np.append(xyz, 1.0))[:3]
    return ((VIEWER_ALIGN @ np.hstack([xyz, np.ones((len(xyz), 1))]).T).T)[:, :3]


def sim3_for_exported_maps(transform_slam_4x4: np.ndarray) -> np.ndarray:
    """Convert Sim(3) estimated in SLAM world frame to exported PLY frame."""
    T = np.asarray(transform_slam_4x4, dtype=np.float64)
    return VIEWER_ALIGN @ T @ VIEWER_ALIGN
