"""
Evidence crops: draw Gemini bboxes on frames and generate SAM2 mask overlays.

Used for both detection evidence (Phase 2) and scene understanding evidence (Phase 3).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# Color palette for different labels
_PALETTE = [
    (220, 60, 60), (60, 120, 220), (60, 180, 60), (200, 140, 40),
    (140, 60, 200), (40, 180, 200), (220, 60, 160), (100, 180, 100),
]


def _color_for_index(i: int) -> tuple[int, int, int]:
    return _PALETTE[i % len(_PALETTE)]


@dataclass
class MaskEntry:
    index: int
    label: str
    mask_path: Path
    overlay_path: Path | None = None


@dataclass
class EvidenceBundle:
    station_id: str
    annotated_path: Path
    masks: list[MaskEntry] = field(default_factory=list)
    bboxes: list[dict[str, Any]] = field(default_factory=list)


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _norm1000_to_pixels(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    """Convert Gemini [ymin, xmin, ymax, xmax] 0-1000 → pixel xyxy."""
    y1, x1, y2, x2 = box
    px1 = int(x1 / 1000 * width)
    py1 = int(y1 / 1000 * height)
    px2 = int(x2 / 1000 * width)
    py2 = int(y2 / 1000 * height)
    px1, px2 = sorted((max(0, px1), min(width - 1, px2)))
    py1, py2 = sorted((max(0, py1), min(height - 1, py2)))
    if px2 <= px1:
        px2 = min(width - 1, px1 + 1)
    if py2 <= py1:
        py2 = min(height - 1, py1 + 1)
    return px1, py1, px2, py2


def _mask_to_rgba_overlay(
    mask: np.ndarray,
    shape_hw: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.45,
) -> Image.Image:
    h, w = shape_hw
    m = mask.astype(bool)
    if m.shape[:2] != (h, w):
        m_img = Image.fromarray((m.astype(np.uint8) * 255))
        m_img = m_img.resize((w, h), Image.Resampling.NEAREST)
        m = np.array(m_img) > 127
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[m, 0] = color[0]
    rgba[m, 1] = color[1]
    rgba[m, 2] = color[2]
    rgba[m, 3] = int(255 * alpha)
    return Image.fromarray(rgba, mode="RGBA")


def generate_station_evidence(
    station_id: str,
    frame_path: Path,
    bboxes: list[dict[str, Any]],
    out_dir: Path,
    *,
    hf_token: str = "",
    max_side: int = 1920,
) -> EvidenceBundle:
    """
    Generate annotated image + SAM2 masks for one scene understanding station.

    bboxes: list of {"label": str, "box": [y1, x1, y2, x2] (0-1000), "description": str}
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    if not frame_path.exists():
        logger.warning("Frame not found for evidence: %s", frame_path)
        return EvidenceBundle(station_id=station_id, annotated_path=frame_path, bboxes=bboxes)

    img = Image.open(frame_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        w, h = img.size

    # Draw bboxes
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    font = _load_font(14)
    for i, bb in enumerate(bboxes):
        box = bb.get("box")
        label = str(bb.get("label", f"obj_{i}"))
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = _norm1000_to_pixels(list(box), w, h)
        color = _color_for_index(i)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = f"{i}: {label}"[:40]
        ty = max(0, y1 - 18)
        tw = min(w, x1 + 8 + 7 * len(tag))
        draw.rectangle([x1, ty, tw, ty + 16], fill=color)
        draw.text((x1 + 4, ty + 1), tag, fill=(255, 255, 255), font=font)

    annotated_path = out_dir / "annotated.jpg"
    annotated.save(annotated_path, format="JPEG", quality=90)

    # SAM2 masks (optional)
    mask_entries: list[MaskEntry] = []
    use_sam2 = os.getenv("USE_SAM2", "true").strip().lower() in {"1", "true", "yes"}
    if use_sam2 and bboxes:
        try:
            from report.sam2_helper import segment_boxes
            for i, bb in enumerate(bboxes):
                box = bb.get("box")
                label = str(bb.get("label", f"obj_{i}"))
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = _norm1000_to_pixels(list(box), w, h)
                masks = segment_boxes(img, [[x1, y1, x2, y2]], hf_token=hf_token)
                if not masks:
                    continue
                mask = masks[0]
                mask_path = masks_dir / f"mask_{i}.png"
                Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_path)
                overlay = _mask_to_rgba_overlay(mask, (h, w), _color_for_index(i))
                overlay_path = masks_dir / f"mask_{i}_overlay.png"
                overlay.save(overlay_path)
                mask_entries.append(MaskEntry(index=i, label=label, mask_path=mask_path, overlay_path=overlay_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("SAM2 masks skipped for station %s: %s", station_id, exc)

    return EvidenceBundle(
        station_id=station_id,
        annotated_path=annotated_path,
        masks=mask_entries,
        bboxes=bboxes,
    )


def generate_detection_evidence(
    instance: dict[str, Any],
    frames_dir: Path,
    out_dir: Path,
    *,
    hf_token: str = "",
) -> EvidenceBundle | None:
    """Generate annotated best-frame for a tracked instance."""
    best = instance.get("best")
    if not best:
        return None
    frame_name = best.get("frame")
    bbox_xyxy = best.get("bbox_xyxy")
    if not frame_name or not bbox_xyxy or len(bbox_xyxy) != 4:
        return None

    frame_path = frames_dir / frame_name
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    if not frame_path.exists():
        return None

    img = Image.open(frame_path).convert("RGB")
    w, h = img.size
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    font = _load_font(18)
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    color = (255, 80, 40)
    for t in range(3):
        draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)
    label = str(instance.get("display_name") or instance.get("instance_id") or "instance")
    conf = best.get("confidence")
    if conf:
        label = f"{label} ({conf:.2f})"
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    ty = max(0, y1 - th - 4)
    draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
    draw.text((x1 + 3, ty + 2), label, fill=(0, 0, 0), font=font)

    annotated_path = out_dir / "annotated.jpg"
    annotated.save(annotated_path, format="JPEG", quality=90)

    mask_entries: list[MaskEntry] = []
    use_sam2 = os.getenv("USE_SAM2", "true").strip().lower() in {"1", "true", "yes"}
    if use_sam2:
        try:
            from report.sam2_helper import segment_boxes
            masks = segment_boxes(img, [[x1, y1, x2, y2]], hf_token=hf_token)
            if masks:
                mask_path = masks_dir / "mask_0.png"
                Image.fromarray((masks[0].astype(np.uint8) * 255)).save(mask_path)
                overlay = _mask_to_rgba_overlay(masks[0], (h, w), color)
                overlay_path = masks_dir / "mask_0_overlay.png"
                overlay.save(overlay_path)
                mask_entries.append(MaskEntry(index=0, label=label, mask_path=mask_path, overlay_path=overlay_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("SAM2 mask skipped for instance %s: %s", instance.get("instance_id"), exc)

    return EvidenceBundle(
        station_id=str(instance.get("instance_id") or "instance"),
        annotated_path=annotated_path,
        masks=mask_entries,
        bboxes=[{"label": label, "box": [y1, x1, y2, x2], "description": "best detection"}],
    )
