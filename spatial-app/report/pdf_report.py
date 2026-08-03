"""
Self-contained site report PDF with baked-in bbox/mask evidence images.

Mirrors vpa-pipeline's ``vpa_ai.viz.pdf_report`` approach (reportlab + composite
masks) adapted for single-scan station + instance evidence.
"""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MASK_ALPHA = 0.75
MAX_COMPOSITE_WIDTH = 1400


def _escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def _bullets(text: str) -> list[str]:
    lines: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s*", "", line)
        if line:
            lines.append(line)
    return lines or ["None observed."]


def _resize_max_width(img: Image.Image, max_w: int) -> Image.Image:
    if img.width <= max_w:
        return img
    h = int(img.height * (max_w / img.width))
    return img.resize((max_w, h), Image.Resampling.LANCZOS)


def _color_for_index(i: int) -> tuple[int, int, int]:
    palette = [
        (56, 189, 248),
        (167, 139, 250),
        (251, 146, 60),
        (74, 222, 128),
        (251, 113, 133),
        (250, 204, 21),
    ]
    return palette[i % len(palette)]


def composite_with_masks(
    annotated_path: Path,
    masks_dir: Path | None,
    *,
    alpha: float = DEFAULT_MASK_ALPHA,
) -> Image.Image:
    """Blend binary SAM2 masks onto the annotated JPEG at fixed opacity."""
    base = Image.open(annotated_path).convert("RGBA")
    if masks_dir is None or not masks_dir.is_dir():
        return _resize_max_width(base.convert("RGB"), MAX_COMPOSITE_WIDTH)

    a = int(255 * max(0.0, min(1.0, alpha)))
    mask_files = sorted(
        p for p in masks_dir.glob("mask_*.png") if not p.name.endswith("_overlay.png")
    )
    for i, mask_path in enumerate(mask_files):
        mask = np.array(Image.open(mask_path).convert("L"))
        if mask.shape[:2] != (base.height, base.width):
            mask_img = Image.fromarray(mask).resize(base.size, Image.Resampling.NEAREST)
            mask = np.array(mask_img)
        m = mask > 127
        color = _color_for_index(i)
        overlay = np.zeros((base.height, base.width, 4), dtype=np.uint8)
        overlay[m, 0] = color[0]
        overlay[m, 1] = color[1]
        overlay[m, 2] = color[2]
        overlay[m, 3] = a
        base = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return _resize_max_width(base.convert("RGB"), MAX_COMPOSITE_WIDTH)


def _pdf_inline(text: str) -> str:
    """Escape text and convert **bold** to reportlab <b> tags."""
    parts = re.split(r"(\*\*.+?\*\*)", text or "")
    bits: list[str] = []
    for part in parts:
        m = re.fullmatch(r"\*\*(.+)\*\*", part)
        if m:
            bits.append(f"<b>{_escape(m.group(1))}</b>")
        else:
            bits.append(_escape(part))
    return "".join(bits)


def generate_pdf(
    html_path: Path | None = None,
    pdf_path: Path | None = None,
    *,
    run_dir: Path | None = None,
    station_analyses: list[dict[str, Any]] | None = None,
    site_synthesis: dict[str, Any] | None = None,
    run_result: dict[str, Any] | None = None,
    evidence_dir: Path | None = None,
    mask_alpha: float = DEFAULT_MASK_ALPHA,
    include_instances: bool = False,
) -> Path:
    """
    Build a standalone PDF with station evidence images (+ optional instances).

    Site reports should pass ``include_instances=False`` so prior chat detections
    are not mixed into the walk report.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image as RLImage,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
        )
    except ImportError as exc:
        logger.error("reportlab is required for PDF export: pip install reportlab")
        raise RuntimeError(
            "PDF export requires reportlab. Install with: pip install reportlab"
        ) from exc

    if run_dir is None:
        if html_path is None:
            raise ValueError("generate_pdf requires run_dir or html_path")
        run_dir = Path(html_path).resolve().parents[1]
    run_dir = Path(run_dir)
    evidence_dir = Path(evidence_dir) if evidence_dir else run_dir / "evidence"
    out = Path(pdf_path) if pdf_path else run_dir / "report" / "site_report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    if station_analyses is None:
        fa = run_dir / "scene" / "frame_analyses.json"
        station_analyses = (
            __import__("json").loads(fa.read_text(encoding="utf-8"))
            if fa.exists()
            else []
        )
    if site_synthesis is None:
        syn = run_dir / "scene" / "site_synthesis.json"
        site_synthesis = (
            __import__("json").loads(syn.read_text(encoding="utf-8"))
            if syn.exists()
            else {}
        )
    if run_result is None:
        rj = run_dir / "result.json"
        run_result = (
            __import__("json").loads(rj.read_text(encoding="utf-8"))
            if rj.exists()
            else {}
        )

    station_analyses = station_analyses or []
    site_synthesis = site_synthesis or {}
    run_result = run_result or {}

    instances: list[dict[str, Any]] = []
    totals: dict[str, Any] = {}
    if include_instances:
        instances_payload = run_result.get("instances") or {}
        if isinstance(instances_payload, list):
            instances = instances_payload
        else:
            instances = instances_payload.get("instances") or []
            totals = instances_payload.get("totals") or {}
        if not instances:
            ij = run_dir / "instances.json"
            if ij.exists():
                try:
                    inst = __import__("json").loads(ij.read_text(encoding="utf-8"))
                    if isinstance(inst, list):
                        instances = inst
                    else:
                        instances = inst.get("instances") or []
                        totals = inst.get("totals") or {}
                except Exception:  # noqa: BLE001
                    pass

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitlePdf",
        parent=styles["Title"],
        fontSize=18,
        spaceAfter=10,
        alignment=TA_LEFT,
    )
    h2 = ParagraphStyle(
        "H2Pdf", parent=styles["Heading2"], fontSize=13, spaceBefore=8, spaceAfter=6
    )
    h3 = ParagraphStyle(
        "H3Pdf", parent=styles["Heading3"], fontSize=11, spaceBefore=6, spaceAfter=4
    )
    body = ParagraphStyle(
        "BodyPdf", parent=styles["BodyText"], fontSize=9, leading=12, spaceAfter=4
    )
    small = ParagraphStyle(
        "SmallPdf",
        parent=styles["BodyText"],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#334155"),
    )

    page = landscape(A4)
    doc = SimpleDocTemplate(
        str(out),
        pagesize=page,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )
    story: list = []

    run_id = str(run_result.get("run_id") or run_dir.name)
    n_stations = int(site_synthesis.get("n_stations") or len(station_analyses) or 0)
    coverage = float(site_synthesis.get("coverage_fraction") or 0.0)
    stella_source = str(run_result.get("stella_source") or "")

    story.append(Paragraph(_escape(f"Spatial GPT Report — {run_id}"), title_style))
    story.append(
        Paragraph(
            f"<b>Stations:</b> {n_stations} &nbsp;|&nbsp; "
            f"<b>Path span:</b> {coverage:.0%} &nbsp;|&nbsp; "
            f"<b>Trajectory:</b> {_escape(stella_source or 'n/a')} &nbsp;|&nbsp; "
            f"<b>Mask opacity:</b> {int(mask_alpha * 100)}% (baked)<br/>"
            f"Scene stations only — prior chat detections are not included.",
            small,
        )
    )
    story.append(Spacer(1, 8))

    report_text = str(site_synthesis.get("report_text") or "").strip()
    if report_text:
        story.append(Paragraph("Site report", h2))
        for line in report_text.replace("\r\n", "\n").split("\n"):
            stripped = line.strip()
            if not stripped:
                story.append(Spacer(1, 4))
                continue
            if re.fullmatch(r"-{3,}|_{3,}|\*{3,}", stripped):
                story.append(Spacer(1, 6))
                continue
            heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if heading:
                story.append(Paragraph(_pdf_inline(heading.group(2).strip()), h3))
                continue
            bullet = re.match(r"^(\s*)([-*•])\s+(.*)$", line)
            if bullet:
                story.append(Paragraph(f"• {_pdf_inline(bullet.group(3).strip())}", body))
                continue
            numbered = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
            if numbered:
                story.append(
                    Paragraph(
                        f"{numbered.group(2)}. {_pdf_inline(numbered.group(3).strip())}",
                        body,
                    )
                )
                continue
            story.append(Paragraph(_pdf_inline(stripped), body))

    usable_w = float(page[0] - doc.leftMargin - doc.rightMargin)
    max_img_w = usable_w
    max_img_h = float(page[1]) * 0.42

    with tempfile.TemporaryDirectory(prefix="site_pdf_") as tmp:
        tmp_dir = Path(tmp)

        if include_instances and instances:
            story.append(PageBreak())
            story.append(Paragraph("Object detection &amp; tracking", h2))
            by_cat = totals.get("by_category") or {}
            if by_cat:
                cat_txt = " &nbsp;|&nbsp; ".join(
                    f"<b>{_escape(str(k))}</b>: {v}" for k, v in sorted(by_cat.items())
                )
                story.append(Paragraph(cat_txt, small))

            for inst in instances:
                iid = str(inst.get("instance_id") or "")
                display = str(inst.get("display_name") or iid)
                best = inst.get("best") or {}
                det_count = int(inst.get("detection_count") or 0)
                conf = best.get("confidence")
                conf_str = f"{float(conf):.2f}" if conf is not None else "?"
                story.append(Paragraph(_escape(display), h3))
                story.append(
                    Paragraph(
                        f"Detections: {det_count} &nbsp;|&nbsp; Best conf: {conf_str} "
                        f"&nbsp;|&nbsp; Frame: {_escape(str(best.get('frame') or '—'))}",
                        small,
                    )
                )
                ann = evidence_dir / iid / "annotated.jpg"
                if ann.is_file():
                    composite = composite_with_masks(
                        ann, evidence_dir / iid / "masks", alpha=mask_alpha
                    )
                    out_img = tmp_dir / f"inst_{iid}.jpg"
                    composite.save(out_img, format="JPEG", quality=88)
                    scale = min(
                        max_img_w / float(composite.width),
                        max_img_h / float(composite.height),
                        1.0,
                    )
                    story.append(
                        RLImage(
                            str(out_img),
                            width=float(composite.width) * scale,
                            height=float(composite.height) * scale,
                        )
                    )
                else:
                    story.append(Paragraph("<i>No evidence image</i>", small))
                story.append(Spacer(1, 6))

        for analysis in station_analyses:
            if analysis.get("error"):
                continue
            sid = str(analysis.get("station_id") or "?")
            story.append(PageBreak())
            wf = float(analysis.get("walk_fraction") or 0.0)
            severity = int(analysis.get("severity") or 1)
            frame_name = str(analysis.get("frame_name") or "")
            story.append(
                Paragraph(
                    f"{_escape(sid)} — walk {wf:.0%} — severity {severity}",
                    h2,
                )
            )
            story.append(
                Paragraph(
                    f"<b>Frame:</b> {_escape(frame_name)} &nbsp;|&nbsp; "
                    f"<b>Location:</b> {_escape(str(analysis.get('location') or '—'))}",
                    small,
                )
            )
            story.append(
                Paragraph(
                    f"<b>Objects:</b> {_escape(str(analysis.get('objects_present') or '—'))}",
                    body,
                )
            )
            for title, key in (
                ("Activities", "activities"),
                ("Equipment", "equipment"),
                ("Issues", "issues"),
            ):
                story.append(Paragraph(title, h3))
                for line in _bullets(str(analysis.get(key) or ""))[:6]:
                    story.append(Paragraph(f"• {_escape(line)}", body))

            ann = evidence_dir / sid / "annotated.jpg"
            if ann.is_file():
                composite = composite_with_masks(
                    ann, evidence_dir / sid / "masks", alpha=mask_alpha
                )
                out_img = tmp_dir / f"{sid}.jpg"
                composite.save(out_img, format="JPEG", quality=88)
                scale = min(
                    max_img_w / float(composite.width),
                    max_img_h / float(composite.height),
                    1.0,
                )
                story.append(Spacer(1, 6))
                story.append(
                    RLImage(
                        str(out_img),
                        width=float(composite.width) * scale,
                        height=float(composite.height) * scale,
                    )
                )
            else:
                story.append(Paragraph("<i>No station evidence image</i>", small))

        doc.build(story)

    logger.info("PDF report written: %s (%d bytes)", out, out.stat().st_size)
    return out
