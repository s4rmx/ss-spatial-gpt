"""Draw Gemini bboxes on equirect frames and optionally run SAM2 masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vpa_ai.config import Settings
from vpa_ai.models.vqa_result import BboxAnnotation, PairVqaResult


@dataclass
class MaskEntry:
    scan: str
    index: int
    label: str
    mask_path: Path
    overlay_path: Path | None = None


@dataclass
class EvidenceBundle:
    pair_id: str
    scan1_annotated: Path
    scan2_annotated: Path
    masks: list[MaskEntry] = field(default_factory=list)


SCAN_COLORS = {
    "scan1": (220, 60, 60),
    "scan2": (60, 120, 220),
}


def _resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def _norm_box_to_pixels(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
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


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_bboxes(
    image: Image.Image,
    bboxes: list[BboxAnnotation],
    *,
    scan: str,
) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = _load_font()
    color = SCAN_COLORS[scan]
    w, h = out.size

    for i, bb in enumerate(bboxes):
        if bb.scan != scan:
            continue
        x1, y1, x2, y2 = _norm_box_to_pixels(bb.box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = f"{i}: {bb.label}"[:48]
        text_y = max(0, y1 - 18)
        draw.rectangle([x1, text_y, min(w, x1 + 8 + 7 * len(tag)), text_y + 16], fill=color)
        draw.text((x1 + 4, text_y + 1), tag, fill=(255, 255, 255), font=font)
    return out


def _mask_to_overlay(mask: np.ndarray, shape_hw: tuple[int, int], color: tuple[int, int, int], alpha: float = 0.45) -> Image.Image:
    """Create transparent RGBA layer containing only the mask tint."""
    h, w = shape_hw
    m = mask.astype(bool)
    if m.shape[:2] != (h, w):
        from PIL import Image as PILImage

        m_img = PILImage.fromarray((mask.astype(np.uint8) * 255))
        m_img = m_img.resize((w, h), PILImage.Resampling.NEAREST)
        m = np.array(m_img) > 127
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[m, 0] = color[0]
    rgba[m, 1] = color[1]
    rgba[m, 2] = color[2]
    rgba[m, 3] = int(255 * alpha)
    return Image.fromarray(rgba, mode="RGBA")


def _save_jpeg(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=90)
    return path


def _process_pair(vqa: PairVqaResult, out_dir: Path, settings: Settings) -> EvidenceBundle:
    pair_dir = out_dir / vqa.pair_id
    pair_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = pair_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    img1 = _resize_max_side(Image.open(vqa.run1_image).convert("RGB"), settings.image_max_side)
    img2 = _resize_max_side(Image.open(vqa.run2_image).convert("RGB"), settings.image_max_side)

    ann1 = _draw_bboxes(img1, vqa.bboxes, scan="scan1")
    ann2 = _draw_bboxes(img2, vqa.bboxes, scan="scan2")

    scan1_path = _save_jpeg(ann1, pair_dir / "scan1_annotated.jpg")
    scan2_path = _save_jpeg(ann2, pair_dir / "scan2_annotated.jpg")

    mask_entries: list[MaskEntry] = []
    if settings.use_sam2 and vqa.bboxes:
        from vpa_ai.viz import sam2_helper

        try:
            for i, bb in enumerate(vqa.bboxes):
                base = img1 if bb.scan == "scan1" else img2
                w, h = base.size
                x1, y1, x2, y2 = _norm_box_to_pixels(bb.box, w, h)
                masks = sam2_helper.segment_boxes(base, [[x1, y1, x2, y2]], hf_token=settings.hf_token)
                if not masks:
                    continue
                mask = masks[0]
                mask_path = masks_dir / f"{bb.scan}_{i}.png"
                Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_path)

                overlay = _mask_to_overlay(mask, (h, w), SCAN_COLORS[bb.scan], alpha=0.45)
                overlay_path = masks_dir / f"{bb.scan}_{i}_overlay.png"
                overlay.save(overlay_path)
                mask_entries.append(
                    MaskEntry(scan=bb.scan, index=i, label=bb.label, mask_path=mask_path, overlay_path=overlay_path)
                )
        except Exception as exc:  # noqa: BLE001 — keep report usable when HF/SAM2/DNS fails
            print(f"[warn] SAM2 masks skipped for {vqa.pair_id}: {exc}")
            mask_entries = []

    return EvidenceBundle(
        pair_id=vqa.pair_id,
        scan1_annotated=scan1_path,
        scan2_annotated=scan2_path,
        masks=mask_entries,
    )


def generate_evidence(
    vqa_list: list[PairVqaResult],
    out_dir: Path,
    settings: Settings,
) -> dict[str, EvidenceBundle]:
    """Render annotated equirect images and optional SAM2 masks per pair."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles: dict[str, EvidenceBundle] = {}
    for vqa in vqa_list:
        bundles[vqa.pair_id] = _process_pair(vqa, out_dir, settings)
    return bundles
