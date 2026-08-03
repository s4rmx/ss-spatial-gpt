"""Export a self-contained site report PDF with baked-in mask overlays.

Renders markdown-ish report text (bold/italics/bullets) into ReportLab flowables
and includes the same substantive fields as the HTML report.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from vpa_ai.models.vqa_result import PairVqaResult, SiteReportResult
from vpa_ai.viz.evidence_crops import SCAN_COLORS

DEFAULT_MASK_ALPHA = 0.75
MAX_COMPOSITE_WIDTH = 1800

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE_RE = re.compile(r"`([^`]+)`")
_BULLET_RE = re.compile(r"^(\s*)([-*•]|\d+\.)\s+(.*)$")


def _xml_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _inline_md(text: str) -> str:
    """Convert common markdown inline markup to ReportLab rich-text tags."""
    t = _xml_escape(text or "")
    t = _BOLD_RE.sub(r"<b>\1</b>", t)
    t = _ITALIC_RE.sub(r"<i>\1</i>", t)
    t = _CODE_RE.sub(r'<font face="Courier" size="8">\1</font>', t)
    return t


def _strip_bullet_prefix(line: str) -> str | None:
    m = _BULLET_RE.match(line.strip())
    if not m:
        return None
    return m.group(3).strip()


def _md_to_paragraphs(text: str, style: ParagraphStyle, bullet_style: ParagraphStyle | None = None) -> list:
    """Turn markdown-ish multi-line text into ReportLab Paragraphs."""
    bullet_style = bullet_style or style
    out: list = []
    buf: list[str] = []

    def flush_para() -> None:
        nonlocal buf
        if not buf:
            return
        joined = " ".join(buf)
        out.append(Paragraph(_inline_md(joined), style))
        buf = []

    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush_para()
            continue
        bullet = _strip_bullet_prefix(line)
        if bullet is not None:
            flush_para()
            out.append(Paragraph(f"• {_inline_md(bullet)}", bullet_style))
        else:
            buf.append(line.strip())
    flush_para()
    if not out:
        out.append(Paragraph(_inline_md("None observed."), style))
    return out


def _severity_color(severity: int) -> colors.Color:
    mapping = {
        1: colors.HexColor("#6b7280"),
        2: colors.HexColor("#2563eb"),
        3: colors.HexColor("#d97706"),
        4: colors.HexColor("#ea580c"),
        5: colors.HexColor("#dc2626"),
    }
    return mapping.get(severity, colors.HexColor("#6b7280"))


def _resize_max_width(img: Image.Image, max_w: int) -> Image.Image:
    if img.width <= max_w:
        return img
    h = int(img.height * (max_w / img.width))
    return img.resize((max_w, h), Image.Resampling.LANCZOS)


def composite_with_masks(
    annotated_path: Path,
    pair_dir: Path,
    scan: str,
    *,
    alpha: float = DEFAULT_MASK_ALPHA,
) -> Image.Image:
    """Blend binary masks onto the annotated JPEG at fixed opacity."""
    base = Image.open(annotated_path).convert("RGBA")
    masks_dir = pair_dir / "masks"
    if not masks_dir.exists():
        return base.convert("RGB")

    color = SCAN_COLORS.get(scan, (180, 180, 180))
    a = int(255 * max(0.0, min(1.0, alpha)))
    for mask_path in sorted(masks_dir.glob(f"{scan}_*.png")):
        if mask_path.name.endswith("_overlay.png"):
            continue
        mask = np.array(Image.open(mask_path).convert("L"))
        if mask.shape[:2] != (base.height, base.width):
            mask_img = Image.fromarray(mask).resize(base.size, Image.Resampling.NEAREST)
            mask = np.array(mask_img)
        m = mask > 127
        overlay = np.zeros((base.height, base.width, 4), dtype=np.uint8)
        overlay[m, 0] = color[0]
        overlay[m, 1] = color[1]
        overlay[m, 2] = color[2]
        overlay[m, 3] = a
        base = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return _resize_max_width(base.convert("RGB"), MAX_COMPOSITE_WIDTH)


def _load_report(ai_dir: Path) -> SiteReportResult:
    path = ai_dir / "site_change_report.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return SiteReportResult.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _pair_results(report: SiteReportResult) -> list[PairVqaResult]:
    out: list[PairVqaResult] = []
    for section in report.sections:
        vqa = section.get("vqa") if isinstance(section, dict) else None
        if isinstance(vqa, dict):
            out.append(PairVqaResult.model_validate(vqa))
    return out


def _kv_table(rows: list[tuple[str, str]], label_w: float, value_w: float, small: ParagraphStyle) -> Table:
    data = [
        [
            Paragraph(f"<b>{_xml_escape(k)}</b>", small),
            Paragraph(_inline_md(v), small),
        ]
        for k, v in rows
        if v
    ]
    if not data:
        data = [[Paragraph("—", small), Paragraph("—", small)]]
    t = Table(data, colWidths=[label_w, value_w])
    t.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )
    return t


def generate_pdf_report(
    ai_dir: Path,
    *,
    out_path: Path | None = None,
    mask_alpha: float = DEFAULT_MASK_ALPHA,
) -> Path:
    """Build a detailed standalone PDF with text + baked mask/bbox evidence images."""
    ai_dir = Path(ai_dir)
    report = _load_report(ai_dir)
    pairs = _pair_results(report)
    out = out_path or (ai_dir / "site_change_report.pdf")
    evidence_root = ai_dir / "evidence"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitlePdf",
        parent=styles["Title"],
        fontSize=18,
        spaceAfter=6,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#0f172a"),
    )
    h2 = ParagraphStyle(
        "H2Pdf",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#0f172a"),
    )
    h3 = ParagraphStyle(
        "H3Pdf",
        parent=styles["Heading3"],
        fontSize=11,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#1e293b"),
    )
    body = ParagraphStyle(
        "BodyPdf",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        spaceAfter=3,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#0f172a"),
    )
    bullet = ParagraphStyle(
        "BulletPdf",
        parent=body,
        leftIndent=10,
        spaceAfter=2,
        alignment=TA_LEFT,
    )
    small = ParagraphStyle(
        "SmallPdf",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#334155"),
        spaceAfter=2,
    )

    page = landscape(A4)
    doc = SimpleDocTemplate(
        str(out),
        pagesize=page,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
    )
    usable_w = float(page[0] - doc.leftMargin - doc.rightMargin)
    story: list = []

    meta = report.site_metadata or {}
    stats = report.pipeline_stats or {}
    project = meta.get("project_name") or report.title

    # ---- Cover / overview ----
    story.append(Paragraph(_xml_escape(str(project)), title_style))
    story.append(Paragraph(_inline_md(report.title), h2))
    story.append(
        HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceAfter=8)
    )

    mean_vpr = stats.get("mean_vpr_cosim")
    mean_vpr_s = f"{mean_vpr:.3f}" if isinstance(mean_vpr, (int, float)) else "—"
    overview_rows = [
        ("Project", str(meta.get("project_name") or "—")),
        ("Site location", str(meta.get("site_location") or "—")),
        ("Report author", str(meta.get("report_author") or "—")),
        ("Earlier walk", str(meta.get("scan1_label") or "scan1")),
        ("Later walk", str(meta.get("scan2_label") or "scan2")),
        ("Frame skip", str(meta.get("frame_skip") if meta.get("frame_skip") is not None else "—")),
        ("Pairs sampled", str(report.n_pairs_sampled)),
        ("Confident pairs", str(stats.get("n_pairs_confident", "—"))),
        ("Mean VPR cosim", mean_vpr_s),
        ("Matching mode", str(stats.get("matching_mode") or "—")),
        ("Reference frame", str(stats.get("reference_frame") or "—")),
        ("Mask opacity", f"{int(mask_alpha * 100)}% (baked into evidence images)"),
    ]
    story.append(Paragraph("General information", h2))
    story.append(_kv_table(overview_rows, usable_w * 0.22, usable_w * 0.78, small))

    story.append(Paragraph("Executive summary", h2))
    story.extend(_md_to_paragraphs(report.executive_summary, body, bullet))

    themes = report.cross_cutting_themes or []
    if themes:
        story.append(Paragraph("Cross-cutting themes", h2))
        if isinstance(themes, str):
            story.extend(_md_to_paragraphs(themes, body, bullet))
        else:
            for theme in themes:
                story.extend(_md_to_paragraphs(f"- {theme}", body, bullet))

    if report.coverage_note:
        story.append(Paragraph("Coverage and methodology", h2))
        story.extend(_md_to_paragraphs(report.coverage_note, body, bullet))

    # Station index
    letter_by_id = {
        sp.get("pair_id"): sp.get("pair_letter", "")
        for sp in report.sampled_pairs
        if isinstance(sp, dict)
    }
    if pairs:
        story.append(Paragraph("Sampled stations", h2))
        for idx, vqa in enumerate(pairs):
            letter = letter_by_id.get(vqa.pair_id, chr(ord("A") + idx) if idx < 26 else str(idx + 1))
            cats = ", ".join(vqa.categories) or "—"
            story.append(
                Paragraph(
                    f"• <b>Pair {letter}</b> ({_xml_escape(vqa.pair_id)}) — "
                    f"severity {vqa.severity}; walk {vqa.walk_fraction * 100:.0f}%; "
                    f"{_inline_md(cats)}",
                    bullet,
                )
            )

    # ---- Per-pair pages ----
    with tempfile.TemporaryDirectory(prefix="vpa_pdf_") as tmp:
        tmp_dir = Path(tmp)
        for idx, vqa in enumerate(pairs):
            story.append(PageBreak())
            letter = letter_by_id.get(vqa.pair_id, chr(ord("A") + idx) if idx < 26 else str(idx + 1))
            sev_color = _severity_color(vqa.severity)

            header = Table(
                [
                    [
                        Paragraph(
                            f"<b>Pair {letter}:</b> {_xml_escape(vqa.pair_id)}",
                            h2,
                        ),
                        Paragraph(
                            f'<font color="{sev_color.hexval()}"><b>Severity {vqa.severity}</b></font>',
                            h2,
                        ),
                    ]
                ],
                colWidths=[usable_w * 0.75, usable_w * 0.25],
            )
            header.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                    ]
                )
            )
            story.append(header)
            story.append(
                HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceAfter=6)
            )

            conf_bits = []
            if vqa.match_confidence is not None:
                conf_bits.append(f"match_confidence={vqa.match_confidence:.3f}")
            if vqa.vpr_cosim is not None:
                conf_bits.append(f"vpr_cosim={vqa.vpr_cosim:.3f}")
            if vqa.pose_dist_units is not None:
                conf_bits.append(f"pose_dist={vqa.pose_dist_units:.3f} u")
            pose_xy = ""
            if vqa.pose_xy and len(vqa.pose_xy) >= 2:
                pose_xy = f"({vqa.pose_xy[0]:.3f}, {vqa.pose_xy[1]:.3f})"

            meta_rows = [
                ("Location", vqa.location_description or "—"),
                ("Categories", ", ".join(vqa.categories) or "none"),
                ("Walk fraction", f"{vqa.walk_fraction * 100:.1f}%"),
                ("Station XY", pose_xy or "—"),
                ("Match metrics", "; ".join(conf_bits) or "—"),
                ("Ambiguity", vqa.ambiguity_note or "none"),
                ("Numeric evidence", vqa.numeric_evidence or "—"),
            ]
            story.append(_kv_table(meta_rows, usable_w * 0.18, usable_w * 0.82, small))

            # Evidence images first (HTML-like)
            pair_dir = evidence_root / vqa.pair_id
            col_w = usable_w / 2.0 - 2
            max_img_w = col_w - 4
            max_img_h = float(page[1]) * 0.42
            imgs: list = []
            labels_row: list = []
            for scan, label in (("scan1", "Scan 1 — earlier"), ("scan2", "Scan 2 — later")):
                labels_row.append(Paragraph(f"<b>{label}</b>", small))
                ann = pair_dir / f"{scan}_annotated.jpg"
                if not ann.exists():
                    imgs.append(Paragraph("<i>no evidence image</i>", small))
                    continue
                composite = composite_with_masks(ann, pair_dir, scan, alpha=mask_alpha)
                out_img = tmp_dir / f"{vqa.pair_id}_{scan}.jpg"
                composite.save(out_img, format="JPEG", quality=90)
                scale = min(max_img_w / float(composite.width), max_img_h / float(composite.height))
                draw_w = float(composite.width) * scale
                draw_h = float(composite.height) * scale
                imgs.append(RLImage(str(out_img), width=draw_w, height=draw_h))

            if imgs:
                while len(imgs) < 2:
                    imgs.append(Paragraph("", small))
                    labels_row.append(Paragraph("", small))
                story.append(Spacer(1, 8))
                story.append(
                    Table(
                        [labels_row, imgs],
                        colWidths=[col_w, col_w],
                    )
                )

            if vqa.bboxes:
                story.append(Paragraph("Detected regions (bounding boxes)", h3))
                for i, bb in enumerate(vqa.bboxes):
                    story.append(
                        Paragraph(
                            f"• <b>[{_xml_escape(bb.scan)} #{i}]</b> {_inline_md(bb.label)} — "
                            f"{_inline_md(bb.description or '—')}",
                            bullet,
                        )
                    )
            else:
                story.append(Paragraph("Detected regions (bounding boxes)", h3))
                story.append(Paragraph("• No bounding boxes returned for this pair.", bullet))

            for title, text in (
                ("Changes", vqa.changes_summary),
                ("Materials & equipment", vqa.materials_equipment),
                ("Issues observed", vqa.issues_observed),
            ):
                block = [Paragraph(title, h3)]
                block.extend(_md_to_paragraphs(text, body, bullet))
                story.append(KeepTogether(block))

        doc.build(story)

    return out


def export_pdf_from_settings(output_root: Path, *, mask_alpha: float = DEFAULT_MASK_ALPHA) -> Path:
    ai_dir = Path(output_root) / "ai"
    return generate_pdf_report(ai_dir, mask_alpha=mask_alpha)
