"""Tests for matched-pair station midpoint in enrich."""

from __future__ import annotations

import numpy as np

from vpa_ai.io.enrich_trajectory import enrich_pairs


def test_enrich_computes_station_midpoint() -> None:
    pairs = [
        {
            "run1_index": 0,
            "run2_index": 10,
            "combined": 0.9,
            "vpr_cosim": 0.95,
            "pose_dist_units": 0.5,
            "pose_ratio": 0.8,
        }
    ]
    bundle = {
        "poses1_aligned": np.array([[0.0, 0.0, -10.0], [1.0, 0.0, -10.0]], dtype=np.float64),
        "poses2_viewer": np.array([[0.0] * 3] * 20, dtype=np.float64),
    }
    bundle["poses2_viewer"][10] = [2.0, 4.0, -8.0]

    enriched = enrich_pairs(pairs, bundle, conf_min=0.35)
    assert len(enriched) == 1
    p = enriched[0]
    assert p.pose_run1_xyz == [0.0, 0.0, -10.0]
    assert p.pose_run2_xyz == [2.0, 4.0, -8.0]
    assert p.pose_station_xyz == [1.0, 2.0, -9.0]
    assert p.pose_xy == [1.0, 2.0]
    assert p.pose_dist_units == 0.5
