"""Shared single-pair Gemini VQA used by site report and visual evidence tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vpa_ai.config import Settings
from vpa_ai.gemini.client import GeminiClient
from vpa_ai.io.report_context import pair_context_dict
from vpa_ai.io.storage import write_model
from vpa_ai.models.matched_pair import MatchedPairWithTrajectory
from vpa_ai.models.vqa_result import BboxAnnotation, PairVqaResult


def pair_image_info(pair: MatchedPairWithTrajectory, bundle: dict[str, Any]) -> dict[str, str | int | float]:
    p1, p2 = (Path(p) for p in pair.image_paths(bundle))
    return {
        "pair_id": pair.pair_id,
        "run1_index": pair.run1_index,
        "run2_index": pair.run2_index,
        "walk_fraction": pair.walk_fraction,
        "run1_image": str(p1.resolve()),
        "run2_image": str(p2.resolve()),
        "run1_filename": p1.name,
        "run2_filename": p2.name,
    }


def run_pair_vqa(
    settings: Settings,
    pair: MatchedPairWithTrajectory,
    bundle: dict[str, Any],
    *,
    persist: bool = True,
) -> PairVqaResult:
    settings.require_api_key()
    image_info = pair_image_info(pair, bundle)
    p1, p2 = Path(image_info["run1_image"]), Path(image_info["run2_image"])
    client = GeminiClient(settings)
    parsed = client.analyze_pair_change(p1, p2, pair_context_dict(pair))
    vqa = PairVqaResult(
        pair_id=pair.pair_id,
        walk_fraction=pair.walk_fraction,
        pose_xy=pair.pose_xy,
        run1_image=str(image_info["run1_image"]),
        run2_image=str(image_info["run2_image"]),
        changes_summary=str(parsed["changes_summary"]),
        materials_equipment=str(parsed.get("materials_equipment", "")),
        issues_observed=str(parsed.get("issues_observed", "")),
        severity=int(parsed["severity"]),
        categories=list(parsed["categories"]),
        location_description=str(parsed["location_description"]),
        ambiguity_note=str(parsed["ambiguity_note"]),
        numeric_evidence=str(parsed.get("numeric_evidence", "")),
        match_confidence=pair.combined,
        vpr_cosim=pair.vpr_cosim,
        pose_dist_units=pair.pose_dist_units,
        bboxes=[BboxAnnotation.model_validate(b) for b in parsed.get("bboxes", [])],
        raw_text=str(parsed["raw_text"]),
        model=settings.gemini_model,
    )
    if persist:
        write_model(settings.ai_dir() / "pair_vqa" / f"{pair.pair_id}.json", vqa)
    return vqa
