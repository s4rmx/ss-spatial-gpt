"""2D top-down trajectory map with matched-pair markers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vpa_ai.models.matched_pair import MatchedPairWithTrajectory


def plot_trajectory_map(
    bundle: dict[str, Any],
    enriched: list[MatchedPairWithTrajectory],
    out_path: Path,
    title: str = "Matched pairs on camera trajectories (top-down XY)",
) -> Path:
    p1 = np.asarray(bundle["poses1_aligned"])
    p2 = np.asarray(bundle["poses2_viewer"])

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(p1[:, 0], p1[:, 1], "b-", linewidth=1, alpha=0.6, label="run1 aligned")
    ax.plot(p2[:, 0], p2[:, 1], "r-", linewidth=1, alpha=0.6, label="run2 reference")

    if enriched:
        xy = np.array([p.pose_xy for p in enriched])
        ax.scatter(xy[:, 0], xy[:, 1], c="lime", s=40, zorder=5, edgecolors="black", linewidths=0.5)
        for p in enriched:
            ax.annotate(
                p.pair_id,
                (p.pose_xy[0], p.pose_xy[1]),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )

    ax.set_aspect("equal")
    ax.legend(loc="best")
    ax.set_xlabel("X (viewer units)")
    ax.set_ylabel("Y (viewer units)")
    ax.set_title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
