from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vpa_ai.config import Settings
from vpa_ai.models.matched_pair import MatchedPairWithTrajectory


def load_pipeline_summary(output_root: Path) -> dict[str, Any]:
    path = output_root / "pipeline_summary.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_units_disclaimer() -> str:
    return (
        "All geometric distances and trajectory lengths are monocular SLAM units "
        "(internal coordinate units), not verified real-world meters."
    )


def filter_pipeline_stats_for_report(summary: dict[str, Any]) -> dict[str, Any]:
    if not summary:
        return {}
    step3 = summary.get("step3", {})
    step1 = summary.get("step1", {})
    return {
        "pipeline": summary.get("pipeline"),
        "matching_mode": summary.get("matching_mode") or step3.get("matching_mode"),
        "reference_frame": summary.get("reference_frame"),
        "n_pairs_confident": step3.get("confident_pairs"),
        "n_pairs_path_length": step3.get("path_length"),
        "mean_vpr_cosim": step3.get("mean_vpr_cosim"),
        "run2_repeat_fraction": step3.get("run2_repeat_fraction"),
        "run1_n_frames": ((step1.get("run1") or {}).get("n_frames")),
        "run2_n_frames": ((step1.get("run2") or {}).get("n_frames")),
    }


def _manifest_context(settings: Settings) -> dict[str, Any]:
    candidates = [
        settings.output_root / "stella" / "scan1_final" / "manifest.json",
        settings.site_root / "outputs-no-dtw" / "stella" / "scan1_final" / "manifest.json",
        settings.site_root / "outputs" / "stella" / "scan1_final" / "manifest.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                return {
                    "scan1_input": manifest.get("small_images"),
                    "scan2_input": manifest.get("large_images"),
                    "frame_skip": manifest.get("frame_skip"),
                }
            except Exception:
                return {}
    return {}


def build_site_metadata(settings: Settings) -> dict[str, Any]:
    data = {
        "project_name": settings.project_name,
        "site_location": settings.site_location,
        "report_author": settings.report_author,
        "scan1_label": settings.scan1_label,
        "scan2_label": settings.scan2_label,
    }
    data.update(_manifest_context(settings))
    return data


def pair_context_dict(pair: MatchedPairWithTrajectory) -> dict[str, Any]:
    return {
        "pair_id": pair.pair_id,
        "walk_fraction": pair.walk_fraction,
        "pose_xy": pair.pose_xy,
        "run1_index": pair.run1_index,
        "run2_index": pair.run2_index,
        "run1_source_index": pair.run1_source_index,
        "run2_source_index": pair.run2_source_index,
        "match_confidence": pair.combined,
        "vpr_cosim": pair.vpr_cosim,
        "pose_dist_units": pair.pose_dist_units if pair.pose_dist_units is not None else "n/a",
        "path_distance_units": pair.path_distance_run1,
    }
