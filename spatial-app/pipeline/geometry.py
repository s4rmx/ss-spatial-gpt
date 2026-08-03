"""Shared bbox geometry helpers."""

from __future__ import annotations


def iou_xyxy(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    ax1, ay1, ax2, ay2 = [int(v) for v in a]
    bx1, by1, bx2, by2 = [int(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_area_fraction(bbox_xyxy: list[int] | tuple[int, ...], width: int, height: int) -> float:
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    area = max(0, x2 - x1) * max(0, y2 - y1)
    denom = max(1, int(width) * int(height))
    return area / float(denom)


def norm1000_to_xyxy(
    bbox_2d: list[float] | tuple[float, ...],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert Gemini [ymin, xmin, ymax, xmax] in 0–1000 space to pixel xyxy."""
    if len(bbox_2d) != 4:
        raise ValueError(f"bbox_2d must have 4 values, got {bbox_2d!r}")
    ymin, xmin, ymax, xmax = [float(v) for v in bbox_2d]
    x1 = int(round(xmin / 1000.0 * width))
    y1 = int(round(ymin / 1000.0 * height))
    x2 = int(round(xmax / 1000.0 * width))
    y2 = int(round(ymax / 1000.0 * height))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2
