#!/usr/bin/env python3
"""
Client-facing Site Condition PDF for a single 360° walk run.

Same detailed layout / chrome as ChangeAnalysis-Report's scan-to-scan PDF, but
adapted for one scan's station analyses (not before/after pairs).

Uses annotated station JPEGs with bounding boxes only — never SAM2 mask overlays.

Input: a pipeline run directory (e.g. outputs/run_… with scene/ + evidence/).
Output: PDF + images/ + assets/ under ChangeAnalysis-Report/ (or --out-dir).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter as LETTER_PAGE
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
)

from generate_client_pdf import (
    CONTENT_W,
    HEADER_RULE_Y,  # noqa: F401 — kept for parity / future header tweaks
    MARGIN_BOTTOM,
    MARGIN_TOP,
    MARGIN_X,
    PAGE_H,
    PAGE_W,
    SEVERITY_LABEL,
    HeaderFooter,
    _bullets,
    _client_scrub,
    _inline_md,
    _join_clauses,
    _letter,
    _load_client_metadata,
    _logo_flags,
    _meaningful_bullets,
    _meta_get,
    _prepare_logo_assets,
    _split_exec_summary,
    _walk_label,
    _esc,
)

ROOT = Path(__file__).resolve().parent


def _as_list_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(str(x).strip() for x in value if str(x).strip())
    return str(value)


def _scan_date(run_dir: Path) -> str | None:
    for fname in ("status.json", "result.json"):
        p = run_dir / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        sd = data.get("scan_date")
        if sd:
            return str(sd)
    return None


def _load_stations(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "scene" / "frame_analyses.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Generate a site report for this run first "
            "(chat: 'Generate a site report')."
        )
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No station analyses in {path}")
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("error"):
            continue
        out.append(row)
    if not out:
        raise ValueError(f"All station analyses failed in {path}")
    return out


def _load_synthesis(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "scene" / "site_synthesis.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _parse_synthesis_sections(report_text: str) -> dict[str, str]:
    """Split markdown-ish synthesis into named sections."""
    text = (report_text or "").strip()
    if not text:
        return {}
    # Drop leading title line
    text = re.sub(r"^\*\*[^*]+\*\*\s*", "", text)
    parts = re.split(r"\n(?=###\s*\d+\.\s*)", text)
    sections: dict[str, str] = {}
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = re.match(r"###\s*\d+\.\s*([^\n]+)\n?(.*)", part, re.S)
        if not m:
            continue
        title = m.group(1).strip().upper()
        body = m.group(2).strip()
        key = title
        if "EXECUTIVE" in title:
            key = "executive"
        elif "RECOMMEND" in title:
            key = "recommendations"
        elif "SAFETY" in title:
            key = "safety"
        elif "ACTIVITY" in title:
            key = "activity"
        elif "EQUIPMENT" in title or "PLANT" in title:
            key = "equipment"
        elif "MATERIAL" in title or "STOCK" in title:
            key = "materials"
        elif "COVERAGE" in title:
            key = "coverage"
        sections[key] = body
    return sections


def _station_to_vqa(row: dict[str, Any]) -> dict[str, Any]:
    """Map single-scan frame analysis → fields used by the client PDF narrative."""
    activities = _as_list_text(row.get("activities"))
    materials = _as_list_text(row.get("materials"))
    equipment = _as_list_text(row.get("equipment"))
    conditions = _as_list_text(row.get("site_conditions"))
    objects = _as_list_text(row.get("objects_present"))
    issues = _as_list_text(row.get("issues"))

    mat_equip_bits = []
    if materials.strip():
        mat_equip_bits.append(materials.strip())
    if equipment.strip():
        mat_equip_bits.append(equipment.strip())

    # "Observed conditions" play the role that "changes" played in scan-to-scan reports.
    observations: list[str] = []
    for block in (activities, conditions, objects):
        for line in _bullets(block):
            if line.lower().rstrip(".") not in {"none observed", "none", "n/a", "—", "-"}:
                observations.append(line)

    cats: list[str] = []
    blob = f"{activities}\n{materials}\n{equipment}".lower()
    for label, needles in (
        ("structural steel", ("steel", "beam", "column", "truss")),
        ("MEP", ("pipe", "conduit", "duct", "cable", "electrical")),
        ("materials staging", ("staging", "stockpile", "stacked", "storage")),
        ("plant & equipment", ("crane", "scaffold", "vehicle", "truck", "excavator")),
        ("housekeeping / safety", ("hazard", "debris", "trip", "mud", "water", "safety")),
        ("site facilities", ("office", "container", "fence", "perimeter")),
    ):
        if any(n in blob for n in needles):
            cats.append(label)

    bboxes_out: list[dict[str, Any]] = []
    for bb in row.get("bboxes") or []:
        if not isinstance(bb, dict):
            continue
        bboxes_out.append({
            "label": bb.get("label") or "region",
            "description": bb.get("description") or "",
            "scan": "scan1",  # unused label; single-scan report drops visit prefix
        })

    return {
        "station_id": row.get("station_id"),
        "frame_name": row.get("frame_name"),
        "walk_fraction": float(row.get("walk_fraction") or 0.0),
        "severity": int(row.get("severity") or 1),
        "location_description": str(row.get("location") or "").strip(),
        "categories": cats,
        "observations_summary": "\n".join(f"- {x}" for x in observations),
        "materials_equipment": "\n".join(f"- {x}" for x in _bullets("\n".join(mat_equip_bits))),
        "issues_observed": issues,
        "ambiguity_note": "",
        "bboxes": bboxes_out,
    }


def _station_assessment(letter: str, vqa: dict) -> list[str]:
    loc = _client_scrub(vqa.get("location_description") or "this viewpoint")
    sev = int(vqa.get("severity") or 1)
    sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0].lower()
    walk = _walk_label(float(vqa.get("walk_fraction") or 0.0))
    cats = [c for c in (vqa.get("categories") or []) if str(c).lower() != "none"]
    observations = _meaningful_bullets(str(vqa.get("observations_summary") or ""))
    materials = _meaningful_bullets(str(vqa.get("materials_equipment") or ""))
    issues = _meaningful_bullets(str(vqa.get("issues_observed") or ""))

    paras: list[str] = []
    cat_txt = (", ".join(cats)) if cats else "general site conditions"
    loc_disp = (loc[:1].lower() + loc[1:]) if loc else "this viewpoint"
    paras.append(
        f"Station {letter} covers {loc_disp}. "
        f"It sits at {walk.lower()} and is assessed as <b>{sev_name} attention priority</b>, "
        f"with focus on {cat_txt}."
    )

    if observations:
        paras.append(
            "At this viewpoint the walk captured "
            f"{_join_clauses(observations)}. Coloured boxes on the photograph mark "
            "specific items called out below."
        )
    else:
        paras.append(
            "At this viewpoint the panoramic frame shows limited structured activity; "
            "see materials and issues notes for anything of note."
        )

    if materials:
        paras.append(
            "Materials and equipment visible in the frame include "
            f"{_join_clauses(materials)}. This helps characterise staging and "
            "installation readiness in this part of the site."
        )

    if issues:
        paras.append(
            "Site issues that warrant attention at this location: "
            f"{_join_clauses(issues)}. These should be reviewed on site for housekeeping, "
            "safety, and programme impact."
        )
    else:
        paras.append(
            "No material safety or quality issues were identified in the annotated "
            "view for this station."
        )
    return paras


def _build_theme_paragraphs(stations: list[dict]) -> list[str]:
    cat_counts: Counter[str] = Counter()
    sev_counts: Counter[int] = Counter()
    issue_stations: list[str] = []
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        sev_counts[int(vqa.get("severity") or 1)] += 1
        for c in vqa.get("categories") or []:
            cl = str(c).strip()
            if cl and cl.lower() != "none":
                cat_counts[cl] += 1
        if _meaningful_bullets(str(vqa.get("issues_observed") or "")):
            issue_stations.append(letter)

    paras: list[str] = []
    if cat_counts:
        top = ", ".join(f"{k} ({v} stations)" for k, v in cat_counts.most_common(6))
        paras.append(
            f"Across the sampled viewpoints, the most frequently observed themes were: {top}. "
            "Together these indicate where construction, logistics, and supervision attention "
            "is concentrated on this walk."
        )
    paras.append(
        f"Of the {len(stations)} observation points, attention-priority ratings range from "
        "low to elevated, with "
        + ", ".join(
            f"{sev_counts[s]} station{'s' if sev_counts[s] != 1 else ''} at "
            f"{SEVERITY_LABEL.get(s, SEVERITY_LABEL[1])[0].lower()}"
            for s in sorted(sev_counts)
        )
        + "."
    )
    if issue_stations:
        paras.append(
            "Potential site issues (housekeeping, safety, or drainage) were flagged at "
            f"Station{'s' if len(issue_stations) != 1 else ''} "
            + ", ".join(issue_stations)
            + ". These locations are called out in the station pages for follow-up."
        )
    else:
        paras.append(
            "No widespread safety or quality concerns were flagged across the sampled stations; "
            "individual station notes should still be reviewed where local issues appear."
        )
    return paras


def _prepare_images(
    stations: list[dict[str, Any]],
    evidence_root: Path,
    images_out: Path,
    max_side: int = 1600,
) -> dict[str, Path]:
    """Copy bbox-annotated station JPEGs (never mask overlays) into package images/."""
    if images_out.exists():
        # Clear prior pair_* change-analysis leftovers so the package stays clean.
        for stale in images_out.glob("*"):
            if stale.is_file():
                stale.unlink()
    images_out.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, Path] = {}
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        sid = str(vqa.get("station_id") or "")
        src = evidence_root / sid / "annotated.jpg"
        dst = images_out / f"station_{letter}.jpg"
        if src.is_file():
            img = Image.open(src).convert("RGB")
            w, h = img.size
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            img.save(dst, format="JPEG", quality=90)
            mapping[letter] = dst
    return mapping


def build_site_pdf(
    run_dir: Path,
    out_dir: Path,
    *,
    template_assets: Path | None = None,
    metadata_path: Path | None = None,
) -> Path:
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    images_dir = out_dir / "images"
    assets_dir.mkdir(exist_ok=True)
    images_dir.mkdir(exist_ok=True)

    src_assets = Path(template_assets) if template_assets else out_dir / "site_report_html" / "assets"
    _prepare_logo_assets(src_assets, assets_dir)

    raw_stations = _load_stations(run_dir)
    synthesis = _load_synthesis(run_dir)
    syn_sections = _parse_synthesis_sections(str(synthesis.get("report_text") or ""))
    stations = [_station_to_vqa(r) for r in raw_stations]
    image_map = _prepare_images(stations, run_dir / "evidence", images_dir)

    client_meta = _load_client_metadata(metadata_path)
    meta = client_meta
    scan_date = _scan_date(run_dir) or _meta_get(meta, "scan_date", "walk_date")

    styles = getSampleStyleSheet()
    cover_line = ParagraphStyle(
        "CoverLine", parent=styles["Normal"], fontName="Times-Bold", fontSize=13,
        alignment=TA_CENTER, spaceAfter=8, leading=16,
    )
    cover_title = ParagraphStyle(
        "CoverTitle", parent=styles["Normal"], fontName="Times-Bold", fontSize=14,
        alignment=TA_CENTER, spaceAfter=8, leading=18,
    )
    cover_sub = ParagraphStyle(
        "CoverSub", parent=styles["Normal"], fontName="Times-Bold", fontSize=12,
        alignment=TA_CENTER, spaceAfter=8, leading=15,
    )
    body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Times-Roman", fontSize=11,
        leading=16, alignment=TA_JUSTIFY, spaceAfter=8,
    )
    bullet = ParagraphStyle(
        "Bullet", parent=body, leftIndent=14, firstLineIndent=-10, spaceAfter=5, alignment=TA_LEFT,
    )
    section_h = ParagraphStyle(
        "SectionH", parent=styles["Normal"], fontName="Times-Bold", fontSize=13,
        spaceBefore=4, spaceAfter=10, textColor=colors.black,
    )
    toc_h = ParagraphStyle(
        "TocH", parent=styles["Normal"], fontName="Times-Bold", fontSize=13, spaceAfter=14,
    )
    pair_title = ParagraphStyle(
        "PairTitle", parent=styles["Normal"], fontName="Times-Bold", fontSize=13, leading=16,
    )
    sub_h = ParagraphStyle(
        "SubH", parent=styles["Normal"], fontName="Times-BoldItalic", fontSize=11,
        spaceBefore=8, spaceAfter=4,
    )
    small = ParagraphStyle(
        "Small", parent=styles["Normal"], fontName="Times-Roman", fontSize=10, leading=13,
    )
    caption = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontName="Times-BoldItalic", fontSize=10, spaceAfter=3,
    )
    info_label = ParagraphStyle(
        "InfoLabel", parent=styles["Normal"], fontName="Times-Bold", fontSize=11, spaceAfter=2,
    )
    info_value = ParagraphStyle(
        "InfoValue", parent=styles["Normal"], fontName="Times-Roman", fontSize=11, spaceAfter=10,
    )

    out_pdf = out_dir / "Site_Condition_Report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=LETTER_PAGE,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
    )
    story: list = []

    cover_heading = _meta_get(meta, "cover_title", "project_name", default="CONSTRUCTION SITE").upper()
    report_title = _meta_get(meta, "report_title", default="SITE CONDITION REPORT").upper()
    report_subtitle = _meta_get(
        meta, "report_subtitle", default="AUTOMATED 360° SITE WALK ANALYSIS"
    ).upper()
    walk_line = _meta_get(
        meta,
        "walk_line",
        "comparison_line",
        default=(f"SITE WALK — {scan_date}" if scan_date else "SINGLE SITE WALK"),
    ).upper()

    walk_label = _meta_get(meta, "walk_label", "scan_label", default="Site walk")
    if scan_date and scan_date not in walk_label:
        walk_display = f"{walk_label} ({scan_date})"
    else:
        walk_display = walk_label if walk_label else (scan_date or "—")

    project_name = _meta_get(meta, "project_name", default="—")
    site_location = _meta_get(meta, "site_location", default="—")
    report_author = _meta_get(
        meta, "report_author", default="Kodifly / Spatialsense"
    )
    report_type = _meta_get(meta, "report_type", default="Site Condition Report")
    client = _meta_get(meta, "client")
    contractor = _meta_get(meta, "contractor")
    project_code = _meta_get(meta, "project_code")
    purpose = _meta_get(
        meta,
        "purpose",
        default=(
            "This document presents a structured visual record of a single 360° site walk. "
            "For each observation point, the report shows an annotated photograph, describes "
            "what is visible, notes materials and equipment in view, and flags site issues "
            "relevant to construction management and supervision."
        ),
    )

    # ---------- Cover ----------
    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph(_esc(cover_heading), cover_line))
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph(_esc(report_title), cover_title))
    story.append(Paragraph(_esc(report_subtitle), cover_sub))
    story.append(Paragraph(_esc(walk_line), cover_sub))
    story.append(Spacer(1, 0.18 * inch))
    story.append(Paragraph(_esc(purpose), body))

    cover_rows = [
        ("PROJECT:", _esc(project_name)),
        ("SITE LOCATION:", _esc(site_location)),
        ("REPORT AUTHOR:", _esc(report_author)),
        ("SITE WALK:", _esc(walk_display)),
        ("RUN ID:", _esc(run_dir.name)),
        ("OBSERVATION POINTS:", f"{len(stations)} stations sampled along the site walk"),
        ("REPORT TYPE:", _esc(report_type)),
    ]
    for label, value in cover_rows:
        story.append(
            Table(
                [[
                    Paragraph(f"<b>{label}</b>", small),
                    Paragraph(value, small),
                ]],
                colWidths=[CONTENT_W * 0.28, CONTENT_W * 0.72],
            )
        )
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 0.22 * inch))
    if client:
        story.append(Paragraph("CLIENT:", info_label))
        story.append(Paragraph(_esc(client), info_value))
    if contractor:
        story.append(Paragraph("CONTRACTOR:", info_label))
        story.append(Paragraph(_esc(contractor), info_value))
    if project_code:
        story.append(Paragraph("PROJECT CODE:", info_label))
        story.append(Paragraph(_esc(project_code), info_value))

    # ---------- TOC ----------
    story.append(PageBreak())
    story.append(Paragraph("TABLE OF CONTENTS", toc_h))
    toc_items = [
        "Executive Summary",
        "How to read this report",
        "Coverage &amp; Observation Points",
        "Key findings &amp; recommended attention",
    ]
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0]
        toc_items.append(f"Station {letter} — {sev_name} attention priority")
    for title in toc_items:
        story.append(Paragraph(f"• {title}", bullet))

    # ---------- Executive summary ----------
    story.append(PageBreak())
    story.append(Paragraph("EXECUTIVE SUMMARY", section_h))
    exec_src = syn_sections.get("executive") or ""
    intro, bullets = _split_exec_summary(exec_src)
    if not intro and not bullets:
        # Fallback: first paragraph of full synthesis
        intro = _client_scrub((synthesis.get("report_text") or "").split("\n\n")[0][:800])
    if intro:
        story.append(Paragraph(_inline_md(_client_scrub(intro)), body))
    else:
        story.append(
            Paragraph(
                "This summary highlights the main site conditions observed during the walk.",
                body,
            )
        )
    story.append(Paragraph("Principal themes", sub_h))
    theme_bullets = bullets or _meaningful_bullets(syn_sections.get("activity") or "")
    if not theme_bullets:
        theme_bullets = [
            "See station pages for detailed photographic evidence and local findings."
        ]
    for b in theme_bullets[:10]:
        story.append(Paragraph(f"• {_inline_md(_client_scrub(b))}", bullet))

    story.append(Paragraph("Cross-station reading", sub_h))
    for para in _build_theme_paragraphs(stations):
        story.append(Paragraph(para, body))

    story.append(
        Paragraph(
            "The following sections explain how the report is organised, list every observation "
            "point, and then provide a detailed station-by-station record with annotated "
            "photographs and written findings.",
            body,
        )
    )

    # ---------- How to read ----------
    story.append(PageBreak())
    story.append(Paragraph("HOW TO READ THIS REPORT", section_h))
    story.append(
        Paragraph(
            f"Each <b>Station</b> is a viewpoint sampled along the <b>{_esc(walk_label)}</b>. "
            "The photograph is a 360° frame with coloured boxes marking regions called out "
            "in the text (for example plant, staged materials, or a safety concern). "
            "Mask overlays are not used — bounding boxes only.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Attention priority</b> is a practical rating for construction review — from "
            "<i>low</i> (routine / informational) through <i>moderate</i> to higher ratings "
            "where more consequential conditions or risk are evident. It helps prioritise "
            "which viewpoints to inspect first, not as a contractual measure of completed work.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Station pages include: a short written assessment; location and category context; "
            "an annotated photograph; highlighted regions; then structured notes on observed "
            "conditions, materials &amp; equipment, and issues. Areas outside the camera view "
            "at these stations were not assessed.",
            body,
        )
    )

    # ---------- Coverage ----------
    story.append(PageBreak())
    story.append(Paragraph("COVERAGE &amp; OBSERVATION POINTS", section_h))
    n = len(stations)
    story.append(
        Paragraph(
            f"This report is based on a single 360° site walk"
            + (f" dated <b>{_esc(scan_date)}</b>" if scan_date else "")
            + f". Conditions are summarised at <b>{n} observation points</b> spaced from the "
            f"start to the end of the walk route. Stations are labelled <b>A</b> through "
            f"<b>{_letter(n - 1)}</b> so site teams can refer to them in meetings and mark-ups "
            f"without relying on internal processing identifiers.",
            body,
        )
    )
    cov = syn_sections.get("coverage")
    if cov:
        for line in _meaningful_bullets(cov)[:6]:
            story.append(Paragraph(f"• {_inline_md(_client_scrub(line))}", bullet))
    story.append(
        Paragraph(
            "<i>Areas of the site not visible from these observation points were not assessed "
            "in this summary.</i>",
            body,
        )
    )

    story.append(Paragraph("Observation points in this report", sub_h))
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0]
        cats = ", ".join(
            c for c in (vqa.get("categories") or []) if str(c).lower() != "none"
        ) or "general conditions"
        walk = _walk_label(float(vqa.get("walk_fraction") or 0.0))
        loc = _client_scrub(vqa.get("location_description") or "Viewpoint along the walk")
        has_issues = bool(_meaningful_bullets(str(vqa.get("issues_observed") or "")))
        status = "issues flagged" if has_issues else "no urgent issues flagged"
        story.append(
            Paragraph(
                f"• <b>Station {letter}</b> — {sev_name} priority; {walk}; "
                f"{_esc(cats)}. {_esc(loc)}. ({status})",
                bullet,
            )
        )

    # ---------- Key findings ----------
    story.append(PageBreak())
    story.append(Paragraph("KEY FINDINGS &amp; RECOMMENDED ATTENTION", section_h))
    story.append(
        Paragraph(
            "The points below are written for site managers and construction consultants. "
            "They synthesise the station evidence into practical follow-ups.",
            body,
        )
    )

    rec_bullets: list[str] = []
    rec_src = syn_sections.get("recommendations") or ""
    for line in _meaningful_bullets(rec_src)[:8]:
        rec_bullets.append(_esc(_client_scrub(line)))
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        for iss in _meaningful_bullets(str(vqa.get("issues_observed") or ""))[:2]:
            rec_bullets.append(f"<b>Station {letter}</b> — {_esc(iss)}")
    if not rec_bullets:
        rec_bullets.append(
            "No urgent cross-cutting safety issues were flagged; continue routine site "
            "inspections and verify local notes on each station page."
        )
    story.append(Paragraph("Issues to verify on site", sub_h))
    for b in rec_bullets[:14]:
        story.append(Paragraph(f"• {b}", bullet))

    story.append(Paragraph("Condition focus areas", sub_h))
    focus: list[str] = []
    for i, vqa in enumerate(stations):
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        obs = _meaningful_bullets(str(vqa.get("observations_summary") or ""))
        if sev >= 2 and obs:
            focus.append(
                f"<b>Station {letter}</b> — {_esc(_join_clauses(obs, limit=2))}."
            )
    if not focus:
        focus.append(
            "Most stations are informational; focus review on staged materials, plant "
            "positions, and any housekeeping notes on the station pages."
        )
    for b in focus[:10]:
        story.append(Paragraph(f"• {b}", bullet))

    story.append(
        Paragraph(
            "Detailed photographic evidence and full write-ups for every station follow.",
            body,
        )
    )

    # ---------- Station pages ----------
    for i, vqa in enumerate(stations):
        story.append(PageBreak())
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        sev_name, sev_color = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])

        header = Table(
            [[
                Paragraph(f"Station {letter}", pair_title),
                Paragraph(
                    f'<font color="{sev_color.hexval()}"><b>{sev_name} attention priority</b></font>',
                    ParagraphStyle("SevR", parent=pair_title, alignment=TA_RIGHT),
                ),
            ]],
            colWidths=[CONTENT_W * 0.55, CONTENT_W * 0.45],
        )
        story.append(header)
        story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cfcfcf"), spaceAfter=8))

        story.append(Paragraph("Station assessment", sub_h))
        for para in _station_assessment(letter, vqa):
            story.append(Paragraph(para, body))

        loc = _client_scrub(vqa.get("location_description") or "—")
        cats = ", ".join(
            c for c in (vqa.get("categories") or []) if str(c).lower() != "none"
        ) or "—"
        kv = [
            ("Location", loc),
            ("Categories", cats),
            ("Position on walk", _walk_label(float(vqa.get("walk_fraction") or 0.0))),
            ("Source frame", str(vqa.get("frame_name") or "—")),
        ]
        story.append(Paragraph("Station details", sub_h))
        for k, v in kv:
            story.append(
                Table(
                    [[
                        Paragraph(f"<b>{_esc(k)}</b>", small),
                        Paragraph(_inline_md(v), small),
                    ]],
                    colWidths=[CONTENT_W * 0.24, CONTENT_W * 0.76],
                )
            )
            story.append(Spacer(1, 2))

        story.append(Spacer(1, 6))
        story.append(Paragraph("Annotated photograph", sub_h))
        story.append(
            Paragraph(
                f"{_esc(walk_display)}. Boxes mark regions discussed below (bboxes only; no masks).",
                small,
            )
        )
        story.append(Paragraph(_esc(walk_label), caption))

        img_path = image_map.get(letter)
        if img_path and img_path.exists():
            im = Image.open(img_path)
            w, h = im.size
            max_w = CONTENT_W
            max_h = 3.4 * inch
            scale = min(max_w / w, max_h / h)
            story.append(RLImage(str(img_path), width=w * scale, height=h * scale))
        else:
            story.append(Paragraph("<i>Annotated image not available for this station.</i>", small))
        story.append(Spacer(1, 6))

        bboxes = vqa.get("bboxes") or []
        story.append(Paragraph("Highlighted regions", sub_h))
        if bboxes:
            for bb in bboxes:
                if not isinstance(bb, dict):
                    continue
                label = _client_scrub(str(bb.get("label") or "region"))
                desc = _client_scrub(str(bb.get("description") or "—"))
                story.append(
                    Paragraph(
                        f"• <b>{_inline_md(label)}</b> — {_inline_md(desc)}",
                        bullet,
                    )
                )
        else:
            story.append(Paragraph("• No specific regions highlighted for this station.", bullet))

        for title, key in (
            ("Observed conditions", "observations_summary"),
            ("Materials &amp; equipment", "materials_equipment"),
            ("Issues observed", "issues_observed"),
        ):
            items = _meaningful_bullets(str(vqa.get(key) or ""))
            block = [Paragraph(title, sub_h)]
            if items:
                for line in items:
                    block.append(Paragraph(f"• {_inline_md(line)}", bullet))
            else:
                block.append(Paragraph("• None observed at this station.", bullet))
            if key == "issues_observed" and items:
                block.append(
                    Paragraph(
                        "<i>Action:</i> Confirm on site, photograph the current condition, and "
                        "assign housekeeping or safety follow-up as appropriate.",
                        small,
                    )
                )
            story.append(KeepTogether(block))

    hf = HeaderFooter(assets_dir, logos=_logo_flags(meta))
    doc.build(story, onFirstPage=hf, onLaterPages=hf)

    # Drop obsolete change-analysis pair images leftover naming if any remain unused
    stale_map = images_dir / "site_overview_map.png"
    if stale_map.exists():
        stale_map.unlink()

    readme = out_dir / "README.txt"
    readme.write_text(
        "Site Condition Report (client package)\n"
        "======================================\n\n"
        f"PDF: {out_pdf.name}\n"
        "images/  — station annotated photos (bounding boxes only; no SAM2 masks)\n"
        "assets/  — report logos (header-ready)\n\n"
        f"Source run: {run_dir}\n"
        "Generated from single-scan site understanding artefacts "
        "(frame_analyses + site_synthesis + evidence/*/annotated.jpg).\n",
        encoding="utf-8",
    )

    # Persist a copy of the resolved metadata used for this build
    meta_out = {
        **meta,
        "run_id": run_dir.name,
        "scan_date": scan_date,
        "n_stations": len(stations),
        "source_run_dir": str(run_dir),
        "output_pdf": str(out_pdf),
    }
    (out_dir / "last_build_meta.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_pdf


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a client Site Condition PDF (ChangeAnalysis-Report format) "
            "from a single pipeline run directory."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Pipeline run directory, e.g. outputs/run_1785222750400",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT,
        help="Output package directory (default: ChangeAnalysis-Report/)",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "report_metadata.json",
        help="Client-editable project/walk metadata JSON",
    )
    parser.add_argument(
        "--template-assets",
        type=Path,
        default=ROOT / "site_report_html" / "assets",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    pdf = build_site_pdf(
        run_dir,
        args.out_dir.expanduser().resolve(),
        template_assets=args.template_assets,
        metadata_path=args.metadata,
    )
    print(f"PDF -> {pdf}")
    print(f"Metadata -> {args.metadata}")
    print(f"Assets -> {args.out_dir / 'assets'}")
    print(f"Images -> {args.out_dir / 'images'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
