"""Draw detection bboxes and instance overlays onto 360° frames."""

from __future__ import annotations

import colorsys
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _color_for(category: str) -> tuple[int, int, int]:
    rng = random.Random(hash(category) & 0xFFFFFFFF)
    r, g, b = colorsys.hsv_to_rgb(rng.random(), 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _load_font(size: int = 22):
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


def write_overlays(
    run_dir: Path,
    detections: list[dict[str, Any]],
    *,
    jpeg_quality: int = 85,
) -> Path:
    """Write bbox overlays for frames that have detections."""
    frames_dir = run_dir / "frames"
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Missing frames dir: {frames_dir}")

    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in detections:
        name = d.get("frame") or d.get("frame_name")
        if name:
            by_frame[str(name)].append(d)

    overlays_dir = run_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(22)
    written = 0

    for frame_name, insts in sorted(by_frame.items()):
        src = frames_dir / frame_name
        if not src.exists():
            continue
        img = Image.open(src).convert("RGB")
        draw = ImageDraw.Draw(img)
        for inst in insts:
            bbox = inst.get("bbox_xyxy") or inst.get("bbox_2d_xyxy")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cat = str(inst.get("category") or "object")
            conf = inst.get("confidence")
            color = _color_for(cat)
            for t in range(3):
                draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)
            label = f"{cat}"
            if conf is not None:
                try:
                    label = f"{cat} {float(conf):.2f}"
                except (TypeError, ValueError):
                    pass
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            ty = max(0, y1 - th - 4)
            draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
            draw.text((x1 + 3, ty + 2), label, fill=(0, 0, 0), font=font)

        img.save(overlays_dir / frame_name, quality=jpeg_quality, optimize=True)
        written += 1

    logger.info("Wrote %s detection overlays → %s", written, overlays_dir)
    return overlays_dir


def write_instance_overlays(
    run_dir: Path,
    instances_payload: dict[str, Any],
    *,
    jpeg_quality: int = 85,
) -> Path:
    """Overlay tracked instance IDs onto frames."""
    frames_dir = run_dir / "frames"
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Missing frames dir: {frames_dir}")

    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in instances_payload.get("instances") or []:
        display = str(inst.get("display_name") or inst.get("instance_id") or "instance")
        category = str(inst.get("category") or "object")
        for fr in inst.get("frames") or []:
            name = fr.get("frame")
            bbox = fr.get("bbox_xyxy")
            if not name or not bbox or len(bbox) != 4:
                continue
            by_frame[str(name)].append({
                "display_name": display,
                "category": category,
                "bbox_xyxy": bbox,
                "confidence": fr.get("confidence"),
            })

    overlays_dir = run_dir / "overlays_instances"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(20)
    written = 0

    for frame_name, insts in sorted(by_frame.items()):
        src = frames_dir / frame_name
        if not src.exists():
            continue
        img = Image.open(src).convert("RGB")
        draw = ImageDraw.Draw(img)
        for inst in insts:
            x1, y1, x2, y2 = [int(v) for v in inst["bbox_xyxy"]]
            color = _color_for(str(inst["category"]))
            for t in range(3):
                draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)
            label = str(inst["display_name"])
            conf = inst.get("confidence")
            if conf is not None:
                try:
                    label = f"{label} {float(conf):.2f}"
                except (TypeError, ValueError):
                    pass
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            ty = max(0, y1 - th - 4)
            draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
            draw.text((x1 + 3, ty + 2), label, fill=(0, 0, 0), font=font)

        img.save(overlays_dir / frame_name, quality=jpeg_quality, optimize=True)
        written += 1

    logger.info("Wrote %s instance overlays → %s", written, overlays_dir)
    return overlays_dir
