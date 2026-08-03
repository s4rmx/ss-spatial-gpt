"""Tool 3: portal-ready visual evidence for one pair (cache or on-demand)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from vpa_ai.config import Settings
from vpa_ai.flows.pair_vqa import run_pair_vqa
from vpa_ai.flows.point_query import _load_enriched, find_pair
from vpa_ai.io.storage import ensure_ai_dirs, write_json
from vpa_ai.models.vqa_result import PairVqaResult
from vpa_ai.tools.schemas import MaskAsset, ToolResult, VisualEvidenceResult
from vpa_ai.viz.evidence_crops import generate_evidence


def _evidence_complete(pair_dir: Path, vqa: PairVqaResult, settings: Settings) -> bool:
    if not (pair_dir / "scan1_annotated.jpg").exists():
        return False
    if not (pair_dir / "scan2_annotated.jpg").exists():
        return False
    if not vqa.bboxes:
        return True
    if not settings.use_sam2:
        return True
    masks_dir = pair_dir / "masks"
    for i, bb in enumerate(vqa.bboxes):
        overlay = masks_dir / f"{bb.scan}_{i}_overlay.png"
        if not overlay.exists():
            return False
    return True


def _load_cached_vqa(settings: Settings, pair_id: str) -> PairVqaResult | None:
    path = settings.ai_dir() / "pair_vqa" / f"{pair_id}.json"
    if not path.exists():
        return None
    return PairVqaResult.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _bundle_from_evidence(vqa: PairVqaResult, pair_dir: Path, source: str) -> VisualEvidenceResult:
    masks: list[MaskAsset] = []
    masks_dir = pair_dir / "masks"
    if masks_dir.exists():
        for overlay in sorted(masks_dir.glob("*_overlay.png")):
            m = re.match(r"(scan[12])_(\d+)_overlay\.png$", overlay.name)
            if not m:
                continue
            scan, idx_s = m.group(1), int(m.group(2))
            mask_path = masks_dir / f"{scan}_{idx_s}.png"
            label = next((bb.label for i, bb in enumerate(vqa.bboxes) if bb.scan == scan and i == idx_s), scan)
            masks.append(
                MaskAsset(
                    scan=scan,
                    index=idx_s,
                    label=label,
                    mask_path=str(mask_path),
                    overlay_path=str(overlay),
                )
            )
    return VisualEvidenceResult(
        pair_id=vqa.pair_id,
        source=source,  # type: ignore[arg-type]
        scan1_image=vqa.run1_image,
        scan2_image=vqa.run2_image,
        scan1_annotated=str(pair_dir / "scan1_annotated.jpg"),
        scan2_annotated=str(pair_dir / "scan2_annotated.jpg"),
        bboxes=vqa.bboxes,
        masks=masks,
        vqa=vqa,
    )


def execute_visual_evidence_tool(settings: Settings, *, pair_id: str) -> ToolResult:
    pair_id = (pair_id or "").strip()
    if not pair_id:
        return ToolResult(
            tool="get_visual_evidence",
            status="refused",
            message="pair_id is required for visual evidence.",
        )
    try:
        ensure_ai_dirs(settings.output_root)
        bundle, enriched = _load_enriched(settings)
        pair = find_pair(enriched, pair_id=pair_id)
        pair_dir = settings.ai_dir() / "evidence" / pair_id
        vqa = _load_cached_vqa(settings, pair_id)
        source = "cache"

        if vqa is None:
            vqa = run_pair_vqa(settings, pair, bundle, persist=True)
            source = "generated"

        if not _evidence_complete(pair_dir, vqa, settings):
            generate_evidence([vqa], settings.ai_dir() / "evidence", settings)
            source = "generated"

        result = _bundle_from_evidence(vqa, pair_dir, source)
        out_json = settings.ai_dir() / "visual_evidence" / f"{pair_id}.json"
        write_json(out_json, result.to_tool_dict())
        return ToolResult(
            tool="get_visual_evidence",
            status="ok",
            message=f"Visual evidence ready for {pair_id} ({source}).",
            data={**result.to_tool_dict(), "payload_path": str(out_json)},
        )
    except KeyError:
        return ToolResult(
            tool="get_visual_evidence",
            status="error",
            message=f"pair_id not found: {pair_id}.",
        )
    except Exception as exc:
        return ToolResult(
            tool="get_visual_evidence",
            status="error",
            message=str(exc),
        )
