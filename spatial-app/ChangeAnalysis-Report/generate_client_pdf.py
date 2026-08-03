#!/usr/bin/env python3
"""
Client-facing Site Visual Progress PDF for ChangeAnalysis-Report.

Layout follows ChangeAnalysis-Report/site_report_html/index.html.
Uses annotated before/after images only (no SAM2 mask overlays).
Strips pipeline/tech metrics (pair IDs, VPR, cosine sim, pose XY, etc.).

Does NOT modify vpa_ai site_report.py — standalone exporter.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from collections import Counter

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter as LETTER_PAGE
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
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

PAGE_W, PAGE_H = LETTER_PAGE
MARGIN_X = 1.0 * inch
MARGIN_TOP = 1.15 * inch
MARGIN_BOTTOM = 0.65 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X
CHIP_NAVY = (11, 21, 51, 255)  # #0b1533
HEADER_RULE_Y = PAGE_H - 0.92 * inch

SEVERITY_LABEL = {
    1: ("Low", colors.HexColor("#6b6b6b")),
    2: ("Moderate", colors.HexColor("#1a56c4")),
    3: ("Elevated", colors.HexColor("#b45309")),
    4: ("High", colors.HexColor("#c2410c")),
    5: ("Critical", colors.HexColor("#b3261e")),
}

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_BULLET_RE = re.compile(r"^([-*•]|\d+\.)\s+(.*)$")


def _esc(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _inline_md(text: str) -> str:
    t = _esc(text or "")
    t = _BOLD_RE.sub(r"<b>\1</b>", t)
    t = _ITALIC_RE.sub(r"<i>\1</i>", t)
    return t


def _bullets(text: str) -> list[str]:
    lines: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _BULLET_RE.match(line)
        lines.append(m.group(2).strip() if m else line)
    return lines or ["None observed."]


def _split_exec_summary(text: str) -> tuple[str, list[str]]:
    """First non-bullet paragraph + remaining bullets."""
    paras: list[str] = []
    bullets: list[str] = []
    buf: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        m = _BULLET_RE.match(line)
        if m:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            bullets.append(m.group(2).strip())
        else:
            buf.append(line)
    if buf:
        paras.append(" ".join(buf))
    intro = paras[0] if paras else ""
    return intro, bullets


def _walk_label(frac: float) -> str:
    pct = max(0.0, min(100.0, float(frac) * 100.0))
    if pct <= 2:
        return "Start of walk"
    if pct >= 98:
        return "End of walk"
    return f"{pct:.0f}% along the walk"


def _letter(i: int) -> str:
    return chr(ord("A") + i) if i < 26 else str(i + 1)


# Strip pipeline / CV jargon that is meaningless to site managers.
_TECH_STRIP = [
    re.compile(r"\(?\s*pose_dist(?:_units?)?\s*[:=]\s*[\d.]+\s*(?:SLAM\s+units?)?\s*\)?", re.I),
    re.compile(r"\(?\s*match_confidence\s*[:=]\s*[\d.]+\s*\)?", re.I),
    re.compile(r"\(?\s*vpr[_\s-]?cosim\s*[:=]\s*[\d.]+\s*\)?", re.I),
    re.compile(r"\(?\s*cosine\s+similarity\s*[:=]?\s*[\d.]+\s*\)?", re.I),
    re.compile(r"\bmean\s+VPR\s+cosine\s+similarity\s+of\s+[\d.]+\b", re.I),
    re.compile(r"\b\d+\s+confident\s+image\s+pairs\b", re.I),
    re.compile(r"\bmonocular\s+SLAM\s+units?\b[^.]*\.?", re.I),
    re.compile(r"\binternal\s+coordinate\s+units?\b[^.]*\.?", re.I),
    re.compile(r"\bUnits\s+disclaimer:\s*[^\n]*", re.I),
    re.compile(r"\bthe\s+pipeline\s+identified\b[^.]*\.?", re.I),
    re.compile(r"\bnodtw\b", re.I),
    re.compile(r"\bSAM2?\b", re.I),
    re.compile(r"\bm-\d{5}\b"),
    re.compile(r"\bpair[_\s-]?id\s*[:=]?\s*\S+", re.I),
    re.compile(r"[ \t]{2,}"),
]
_TECH_REWRITE = [
    (re.compile(r"\bsignificant\s+lateral\s+camera\s+offset\b", re.I),
     "a noticeable difference in camera viewpoint"),
    (re.compile(r"\blateral\s+camera\s+offset\b", re.I), "difference in camera viewpoint"),
    (re.compile(r"\bcauses\s+parallax\b", re.I), "shifts how objects line up"),
    (re.compile(r"\bparallax\b", re.I), "viewpoint shift"),
    (re.compile(r"\bscan\s*1\b", re.I), "the earlier visit"),
    (re.compile(r"\bscan\s*2\b", re.I), "the later visit"),
    (re.compile(r"\bbetween the two scans\b", re.I), "between the two site walks"),
    (re.compile(r"\btwo scans\b", re.I), "two site walks"),
]


def _client_scrub(text: str) -> str:
    """Remove / rewrite pipeline jargon for a site-manager audience."""
    t = text or ""
    for pat, repl in _TECH_REWRITE:
        t = pat.sub(repl, t)
    for pat in _TECH_STRIP:
        t = pat.sub(" ", t)
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = t.strip(" ,;.")
    if t:
        t = t[0].upper() + t[1:]
    return t


def _scan_label(scan: str) -> str:
    return "Earlier visit" if scan == "scan1" else "Later visit"


def _content_bbox(im: Image.Image, white_thresh: int = 248) -> tuple[int, int, int, int]:
    im = im.convert("RGBA")
    px = im.load()
    xs: list[int] = []
    ys: list[int] = []
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = px[x, y]
            if a < 12:
                continue
            if r >= white_thresh and g >= white_thresh and b >= white_thresh:
                continue
            xs.append(x)
            ys.append(y)
    if not xs:
        return (0, 0, im.width, im.height)
    pad = max(4, min(im.width, im.height) // 40)
    return (
        max(0, min(xs) - pad),
        max(0, min(ys) - pad),
        min(im.width, max(xs) + pad + 1),
        min(im.height, max(ys) + pad + 1),
    )


def _prepare_logo_assets(src_assets: Path, assets_dir: Path) -> None:
    """Copy and normalise logos so the PDF header renders cleanly."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Netherlands — force RGBA
    nl_src = src_assets / "logo-netherlands.png"
    if nl_src.exists():
        nl = Image.open(nl_src).convert("RGBA")
        nl = nl.crop(_content_bbox(nl, white_thresh=255))
        nl.save(assets_dir / "logo-netherlands.png")

    # Maaksons — crop white square margin so it isn't a huge empty tile
    mk_src = src_assets / "logo-maaksons.jpeg"
    if mk_src.exists():
        mk = Image.open(mk_src).convert("RGBA")
        mk = mk.crop(_content_bbox(mk))
        # place on white so JPEG edges don't look muddy
        bg = Image.new("RGBA", mk.size, (255, 255, 255, 255))
        bg.paste(mk, (0, 0), mk)
        bg.convert("RGB").save(assets_dir / "logo-maaksons.jpeg", quality=92)

    # Kodifly — keep transparent PNG, lightly crop
    kd_src = src_assets / "logo-kodifly.png"
    if kd_src.exists():
        kd = Image.open(kd_src).convert("RGBA")
        kd = kd.crop(_content_bbox(kd, white_thresh=252))
        kd.save(assets_dir / "logo-kodifly.png")

    # Spatialsense — bake onto navy chip once (avoids misaligned roundRect + image)
    ss_src = src_assets / "logo-spatialsense.png"
    if ss_src.exists():
        ss = Image.open(ss_src).convert("RGBA")
        ss = ss.crop(_content_bbox(ss, white_thresh=255))
        target_h = 64
        scale = target_h / ss.height
        ss = ss.resize((max(1, int(ss.width * scale)), target_h), Image.Resampling.LANCZOS)
        pad_x, pad_y = 18, 10
        chip = Image.new("RGBA", (ss.width + 2 * pad_x, ss.height + 2 * pad_y), (0, 0, 0, 0))
        draw = ImageDraw.Draw(chip)
        draw.rounded_rectangle([0, 0, chip.width - 1, chip.height - 1], radius=8, fill=CHIP_NAVY)
        chip.paste(ss, (pad_x, pad_y), ss)
        chip.save(assets_dir / "logo-spatialsense-chip.png")


def _logo_size(path: Path, height: float) -> tuple[float, float]:
    im = Image.open(path)
    w, h = im.size
    return height * (w / h), height


def _logo_flags(meta: dict) -> dict[str, bool]:
    """Parse logos.* toggles from report_metadata.json (default: all on)."""
    defaults = {
        "netherlands": True,
        "maaksons": True,
        "kodifly": True,
        "spatialsense": True,
    }
    raw = meta.get("logos") if isinstance(meta, dict) else None
    if not isinstance(raw, dict):
        return defaults
    out = dict(defaults)
    for key in defaults:
        if key not in raw:
            continue
        val = raw[key]
        if isinstance(val, bool):
            out[key] = val
        elif isinstance(val, (int, float)):
            out[key] = bool(val)
        elif isinstance(val, str):
            out[key] = val.strip().lower() in {"1", "true", "yes", "on"}
    return out


class HeaderFooter:
    """Page chrome matching site_report_html header/footer."""

    def __init__(self, assets: Path, logos: dict[str, bool] | None = None):
        self.assets = assets
        self.logos = logos or {
            "netherlands": True,
            "maaksons": True,
            "kodifly": True,
            "spatialsense": True,
        }

    def __call__(self, canvas, doc):
        canvas.saveState()
        # Logo band sits above the dashed rule
        mid_y = PAGE_H - 0.52 * inch

        nl = self.assets / "logo-netherlands.png"
        maak = self.assets / "logo-maaksons.jpeg"
        kod = self.assets / "logo-kodifly.png"
        ss = self.assets / "logo-spatialsense-chip.png"

        # Left: Netherlands
        if self.logos.get("netherlands", True) and nl.exists():
            w, h = _logo_size(nl, 0.40 * inch)
            canvas.drawImage(
                ImageReader(str(nl)),
                MARGIN_X,
                mid_y - h / 2,
                width=w,
                height=h,
                mask="auto",
                preserveAspectRatio=True,
            )

        # Right: Maaksons | Kodifly | Spatialsense chip (enabled ones keep order / pack right)
        x = PAGE_W - MARGIN_X
        gap = 0.12 * inch
        right_logos = []
        if self.logos.get("spatialsense", True) and ss.exists():
            right_logos.append((ss, 0.28 * inch))
        if self.logos.get("kodifly", True) and kod.exists():
            right_logos.append((kod, 0.30 * inch))
        if self.logos.get("maaksons", True) and maak.exists():
            right_logos.append((maak, 0.42 * inch))

        for path, height in right_logos:
            w, h = _logo_size(path, height)
            x -= w
            canvas.drawImage(
                ImageReader(str(path)),
                x,
                mid_y - h / 2,
                width=w,
                height=h,
                mask="auto",
                preserveAspectRatio=True,
            )
            x -= gap

        # dashed header rule — clearly below all logos
        canvas.setStrokeColor(colors.black)
        canvas.setDash(3, 2)
        canvas.setLineWidth(1.1)
        canvas.line(MARGIN_X + 0.55 * inch, HEADER_RULE_Y, PAGE_W - MARGIN_X - 0.15 * inch, HEADER_RULE_Y)
        canvas.setDash()

        # footer
        canvas.setStrokeColor(colors.HexColor("#bbbbbb"))
        canvas.setLineWidth(0.8)
        canvas.line(MARGIN_X, 0.48 * inch, PAGE_W - MARGIN_X, 0.48 * inch)
        canvas.setFillColor(colors.black)
        canvas.setFont("Times-Roman", 10)
        canvas.drawRightString(PAGE_W - MARGIN_X, 0.30 * inch, f"{doc.page}  |")
        canvas.setFillColor(colors.HexColor("#8c8c8c"))
        canvas.setFont("Times-Roman", 9)
        canvas.drawRightString(PAGE_W - MARGIN_X - 0.35 * inch, 0.30 * inch, "P a g e")
        canvas.restoreState()


def _meaningful_bullets(text: str) -> list[str]:
    items = [_client_scrub(x) for x in _bullets(text)]
    out = []
    for x in items:
        low = x.lower().rstrip(".")
        if low in {"none observed", "none", "n/a", "na", "—", "-"}:
            continue
        if x:
            out.append(x)
    return out


def _join_clauses(items: list[str], limit: int = 4) -> str:
    items = items[:limit]
    if not items:
        return ""
    if len(items) == 1:
        return items[0].rstrip(".")
    if len(items) == 2:
        return f"{items[0].rstrip('.')} and {items[1].rstrip('.')}"
    return "; ".join(x.rstrip(".") for x in items[:-1]) + f"; and {items[-1].rstrip('.')}"


def _station_assessment(letter: str, vqa: dict) -> list[str]:
    """Client-facing narrative paragraphs for a station."""
    loc = _client_scrub(vqa.get("location_description") or "this viewpoint")
    sev = int(vqa.get("severity") or 1)
    sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0].lower()
    walk = _walk_label(float(vqa.get("walk_fraction") or 0.0))
    cats = [c for c in (vqa.get("categories") or []) if str(c).lower() != "none"]
    changes = _meaningful_bullets(str(vqa.get("changes_summary") or ""))
    materials = _meaningful_bullets(str(vqa.get("materials_equipment") or ""))
    issues = _meaningful_bullets(str(vqa.get("issues_observed") or ""))
    amb = _client_scrub(vqa.get("ambiguity_note") or "")
    if amb.lower() in {"", "none", "none.", "n/a", "na"}:
        amb = ""

    paras: list[str] = []
    cat_txt = (", ".join(cats) + " activity") if cats else "general site activity"
    loc_disp = (loc[:1].lower() + loc[1:]) if loc else "this viewpoint"
    paras.append(
        f"Station {letter} covers {loc_disp}. "
        f"It sits at {walk.lower()} and is assessed as <b>{sev_name} change significance</b>, "
        f"with attention primarily on {cat_txt}."
    )

    if changes:
        paras.append(
            "Comparing the earlier and later visits, notable progress includes "
            f"{_join_clauses(changes)}. These differences are marked on the photographs "
            "where specific work areas can be localised."
        )
    else:
        paras.append(
            "Comparing the earlier and later visits, no clear construction progress is "
            "visible at this viewpoint. The built fabric appears largely unchanged, aside from "
            "possible movement of temporary plant, materials, or people."
        )

    if materials:
        paras.append(
            "Materials and equipment visible in the frame include "
            f"{_join_clauses(materials)}. This is useful for understanding staging and "
            "installation readiness in this part of the building."
        )

    if issues:
        paras.append(
            "Site issues that warrant attention at this location: "
            f"{_join_clauses(issues)}. These should be reviewed on site for housekeeping, "
            "safety, and programme impact."
        )
    else:
        paras.append(
            "No material safety or quality issues were identified in the annotated comparison "
            "for this station."
        )

    if amb:
        paras.append(f"Interpretation note: {amb}.")

    return paras


def _build_theme_paragraphs(pairs: list[dict]) -> list[str]:
    cat_counts: Counter[str] = Counter()
    sev_counts: Counter[int] = Counter()
    issue_stations: list[str] = []
    change_stations: list[str] = []
    for i, vqa in enumerate(pairs):
        letter = _letter(i)
        sev_counts[int(vqa.get("severity") or 1)] += 1
        for c in vqa.get("categories") or []:
            cl = str(c).strip().lower()
            if cl and cl != "none":
                cat_counts[cl] += 1
        if _meaningful_bullets(str(vqa.get("issues_observed") or "")):
            issue_stations.append(letter)
        if _meaningful_bullets(str(vqa.get("changes_summary") or "")):
            change_stations.append(letter)

    paras: list[str] = []
    if cat_counts:
        top = ", ".join(f"{k} ({v} stations)" for k, v in cat_counts.most_common(6))
        paras.append(
            f"Across the sampled viewpoints, the most frequently observed themes were: {top}. "
            "Together these indicate where installation, finishing, and logistics effort is "
            "concentrated between the two walks."
        )
    changed = len(change_stations)
    paras.append(
        f"Of the {len(pairs)} observation points, <b>{changed}</b> show clear visual progress "
        f"and <b>{len(pairs) - changed}</b> appear largely unchanged between visits. "
        f"Change significance ratings range from low to elevated, with "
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
    report: dict,
    evidence_root: Path,
    images_out: Path,
    max_side: int = 1600,
) -> dict[str, dict[str, Path]]:
    """Copy annotated JPEGs (bbox only, no masks) into package images/."""
    images_out.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, dict[str, Path]] = {}
    sections = report.get("sections") or []
    for i, sec in enumerate(sections):
        vqa = sec.get("vqa") if isinstance(sec, dict) else None
        if not isinstance(vqa, dict):
            continue
        pid = vqa.get("pair_id") or sec.get("pair_id")
        letter = _letter(i)
        mapping[letter] = {}
        pair_dir = evidence_root / str(pid)
        for scan in ("scan1", "scan2"):
            src = pair_dir / f"{scan}_annotated.jpg"
            dst = images_out / f"pair_{letter}_{scan}.jpg"
            if src.exists():
                img = Image.open(src).convert("RGB")
                w, h = img.size
                scale = min(1.0, max_side / max(w, h))
                if scale < 1.0:
                    img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                img.save(dst, format="JPEG", quality=90)
                mapping[letter][scan] = dst
            else:
                # fall back to empty placeholder later
                pass
    return mapping


def _load_client_metadata(path: Path | None) -> dict:
    """Load user-editable report metadata JSON."""
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Metadata must be a JSON object: {path}")
    return data


def _meta_get(client: dict, *keys: str, default: str = "") -> str:
    for k in keys:
        if k not in client:
            continue
        v = client.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return default


def _walk_display(label: str, date: str = "") -> str:
    label = (label or "").strip()
    date = (date or "").strip()
    if label and date:
        return f"{label} ({date})"
    return label or date or "—"


def build_pdf(
    run_ai_dir: Path,
    out_dir: Path,
    *,
    template_assets: Path | None = None,
    metadata_path: Path | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    images_dir = out_dir / "images"
    assets_dir.mkdir(exist_ok=True)
    images_dir.mkdir(exist_ok=True)

    # Logos from template package (normalised for clean header rendering)
    src_assets = Path(template_assets) if template_assets else out_dir / "site_report_html" / "assets"
    _prepare_logo_assets(src_assets, assets_dir)

    report_path = run_ai_dir / "site_change_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    evidence_root = run_ai_dir / "evidence"
    image_map = _prepare_images(report, evidence_root, images_dir)

    client_meta = _load_client_metadata(metadata_path)
    # Cover / client identity comes only from report_metadata.json (no pipeline assumptions).
    meta = client_meta

    pairs: list[dict] = []
    for sec in report.get("sections") or []:
        vqa = sec.get("vqa") if isinstance(sec, dict) else None
        if isinstance(vqa, dict):
            pairs.append(vqa)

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

    out_pdf = out_dir / "Site_Visual_Progress_Report.pdf"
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
    report_title = _meta_get(meta, "report_title", default="SITE VISUAL PROGRESS REPORT").upper()
    report_subtitle = _meta_get(
        meta, "report_subtitle", default="AUTOMATED SCAN-TO-SCAN COMPARISON"
    ).upper()
    comparison_line = _meta_get(
        meta, "comparison_line", default="EARLIER SITE WALK  vs.  LATER SITE WALK"
    ).upper()

    earlier_label = _meta_get(
        meta, "earlier_walk_label", "scan1_label", default="Earlier site walk"
    )
    later_label = _meta_get(
        meta, "later_walk_label", "scan2_label", default="Later site walk"
    )
    earlier_label = re.sub(r"\s*\(\s*scan\s*1\s*\)", "", earlier_label, flags=re.I).strip() or "Earlier site walk"
    later_label = re.sub(r"\s*\(\s*scan\s*2\s*\)", "", later_label, flags=re.I).strip() or "Later site walk"
    earlier_date = _meta_get(meta, "earlier_walk_date")
    later_date = _meta_get(meta, "later_walk_date")
    earlier = _walk_display(earlier_label, earlier_date)
    later = _walk_display(later_label, later_date)

    project_name = _meta_get(meta, "project_name", default="—")
    site_location = _meta_get(meta, "site_location", default="—")
    report_author = _meta_get(
        meta, "report_author", default="Kodifly / Spatialsense — Visual Progress Analysis"
    )
    report_type = _meta_get(meta, "report_type", default="Client visual progress & change summary")
    client = _meta_get(meta, "client")
    contractor = _meta_get(meta, "contractor")
    project_code = _meta_get(meta, "project_code")
    purpose = _meta_get(
        meta,
        "purpose",
        default=(
            "This document presents a visual progress comparison between two 360° site walks. "
            "For each observation point, the report shows side-by-side photographs from the "
            "earlier and later visits, describes what has changed, notes materials and equipment "
            "in view, and flags site issues relevant to construction management and supervision."
        ),
    )

    # ---------- Cover ----------
    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph(_esc(cover_heading), cover_line))
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph(_esc(report_title), cover_title))
    story.append(Paragraph(_esc(report_subtitle), cover_sub))
    story.append(Paragraph(_esc(comparison_line).replace(" vs. ", " &nbsp;vs.&nbsp; "), cover_sub))
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph(_esc(purpose), body))

    cover_rows = [
        ("PROJECT:", _esc(project_name)),
        ("SITE LOCATION:", _esc(site_location)),
        ("REPORT AUTHOR:", _esc(report_author)),
        ("EARLIER WALK:", _esc(earlier)),
        ("LATER WALK:", _esc(later)),
        ("OBSERVATION POINTS:", f"{len(pairs)} stations sampled along the site walk"),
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
    for i, _ in enumerate(pairs):
        letter = _letter(i)
        sev = int(pairs[i].get("severity") or 1)
        sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0]
        toc_items.append(f"Station {letter} — {sev_name} change significance")

    for title in toc_items:
        story.append(Paragraph(f"• {title}", bullet))

    # ---------- Executive summary ----------
    story.append(PageBreak())
    story.append(Paragraph("EXECUTIVE SUMMARY", section_h))
    intro, bullets = _split_exec_summary(report.get("executive_summary") or "")
    if intro:
        story.append(Paragraph(_inline_md(_client_scrub(intro)), body))
    else:
        story.append(
            Paragraph(
                "This summary highlights the main construction progress observed between the "
                "earlier and later site walks.",
                body,
            )
        )
    story.append(Paragraph("Principal themes", sub_h))
    for b in bullets:
        story.append(Paragraph(f"• {_inline_md(_client_scrub(b))}", bullet))

    story.append(Paragraph("Cross-station reading", sub_h))
    for para in _build_theme_paragraphs(pairs):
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
            f"Each <b>Station</b> is a matched viewpoint along the site walk. The left photograph "
            f"is from the <b>{_esc(earlier_label)}</b>; the right photograph is from the "
            f"<b>{_esc(later_label)}</b>. Coloured boxes on the images mark regions called out "
            f"in the text (for example new MEP piping, masonry layout, or a safety concern).",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Change significance</b> is a practical rating for construction review — from "
            "<i>low</i> (little or no visible progress) through <i>moderate</i> to higher ratings "
            "where more consequential change or risk is evident. It is intended to help prioritise "
            "which viewpoints to inspect first, not as a contractual measure of completed work.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Station pages include: a short written assessment; location and category context; "
            "side-by-side photographs; highlighted regions; then structured notes on observed "
            "changes, materials &amp; equipment, and issues. Areas outside the camera view at "
            "these stations were not assessed.",
            body,
        )
    )

    # ---------- Coverage (client language) ----------
    story.append(PageBreak())
    story.append(Paragraph("COVERAGE &amp; OBSERVATION POINTS", section_h))
    n = len(pairs)
    story.append(
        Paragraph(
            f"This report compares two 360° site walks captured on different dates. "
            f"Change is summarised at <b>{n} observation points</b> spaced from the start to "
            f"the end of the walk route. Stations are labelled <b>A</b> through "
            f"<b>{_letter(n - 1)}</b> so site teams can refer to them in meetings and mark-ups "
            f"without relying on internal processing identifiers.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The walk-through nature of the capture means each station is a panoramic snapshot "
            "of what was visible from that position. Progress behind partitions, above ceilings "
            "not in view, or outside the walked path will not appear here. Where lighting or "
            "viewpoint differences make comparison harder, this is noted under each station.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<i>Areas of the site not visible from these observation points were not assessed "
            "in this summary.</i>",
            body,
        )
    )

    story.append(Paragraph("Observation points in this report", sub_h))
    for i, vqa in enumerate(pairs):
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        sev_name = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])[0]
        cats = ", ".join(
            c for c in (vqa.get("categories") or []) if str(c).lower() != "none"
        ) or "general progress"
        walk = _walk_label(float(vqa.get("walk_fraction") or 0.0))
        loc = _client_scrub(vqa.get("location_description") or "Viewpoint along the walk")
        changed = bool(_meaningful_bullets(str(vqa.get("changes_summary") or "")))
        status = "visible progress" if changed else "little / no visible progress"
        story.append(
            Paragraph(
                f"• <b>Station {letter}</b> — {sev_name} significance; {walk}; "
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
    # Build concrete recommendations from data
    rec_bullets: list[str] = []
    for i, vqa in enumerate(pairs):
        letter = _letter(i)
        issues = _meaningful_bullets(str(vqa.get("issues_observed") or ""))
        for iss in issues[:2]:
            rec_bullets.append(f"<b>Station {letter}</b> — {_esc(iss)}")
    if not rec_bullets:
        rec_bullets.append(
            "No urgent cross-cutting safety issues were flagged; continue routine site "
            "inspections and verify local notes on each station page."
        )
    story.append(Paragraph("Issues to verify on site", sub_h))
    for b in rec_bullets[:12]:
        story.append(Paragraph(f"• {b}", bullet))

    story.append(Paragraph("Progress focus areas", sub_h))
    focus: list[str] = []
    for i, vqa in enumerate(pairs):
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        changes = _meaningful_bullets(str(vqa.get("changes_summary") or ""))
        if sev >= 2 and changes:
            focus.append(
                f"<b>Station {letter}</b> — {_esc(_join_clauses(changes, limit=2))}."
            )
    if not focus:
        focus.append(
            "Most stations show limited change; focus review on material staging readiness "
            "and the next planned installation packages."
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
    for i, vqa in enumerate(pairs):
        story.append(PageBreak())
        letter = _letter(i)
        sev = int(vqa.get("severity") or 1)
        sev_name, sev_color = SEVERITY_LABEL.get(sev, SEVERITY_LABEL[1])

        header = Table(
            [[
                Paragraph(f"Station {letter}", pair_title),
                Paragraph(
                    f'<font color="{sev_color.hexval()}"><b>{sev_name} change significance</b></font>',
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
        amb = _client_scrub(vqa.get("ambiguity_note") or "")
        if amb.strip().lower() in {"", "none", "none.", "n/a", "na"}:
            amb = "No material ambiguity noted for this comparison."

        kv = [
            ("Location", loc),
            ("Categories", cats),
            ("Position on walk", _walk_label(float(vqa.get("walk_fraction") or 0.0))),
            ("Comparison notes", amb),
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
        # Images — annotated only (bboxes, no masks)
        imgs = image_map.get(letter, {})
        story.append(Paragraph("Photographic comparison", sub_h))
        story.append(
            Paragraph(
                f"Left: {_esc(earlier_label)}. Right: {_esc(later_label)}. "
                "Boxes mark regions discussed below.",
                small,
            )
        )
        cap_row = Table(
            [[
                Paragraph(_esc(earlier_label), caption),
                Paragraph(_esc(later_label), caption),
            ]],
            colWidths=[CONTENT_W / 2, CONTENT_W / 2],
        )
        story.append(cap_row)

        col_w = CONTENT_W / 2 - 6
        max_h = 2.25 * inch
        cells = []
        for scan in ("scan1", "scan2"):
            p = imgs.get(scan)
            if p and p.exists():
                im = Image.open(p)
                w, h = im.size
                scale = min(col_w / w, max_h / h)
                cells.append(RLImage(str(p), width=w * scale, height=h * scale))
            else:
                cells.append(Paragraph("<i>Image not available</i>", small))
        story.append(Table([cells], colWidths=[CONTENT_W / 2, CONTENT_W / 2]))
        story.append(Spacer(1, 6))

        bboxes = vqa.get("bboxes") or []
        story.append(Paragraph("Highlighted regions", sub_h))
        if bboxes:
            for bb in bboxes:
                if not isinstance(bb, dict):
                    continue
                scan = _scan_label(str(bb.get("scan") or "scan2"))
                label = _client_scrub(str(bb.get("label") or "region"))
                desc = _client_scrub(str(bb.get("description") or "—"))
                story.append(
                    Paragraph(
                        f"• <b>[{_esc(scan)}]</b> <b>{_inline_md(label)}</b> — {_inline_md(desc)}",
                        bullet,
                    )
                )
        else:
            story.append(Paragraph("• No specific regions highlighted for this station.", bullet))

        for title, key in (
            ("Observed changes", "changes_summary"),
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
            # Add a short implication line
            if key == "changes_summary" and items:
                block.append(
                    Paragraph(
                        "<i>Implication:</i> Treat the items above as the visual evidence of "
                        "progress at this viewpoint between the two walks.",
                        small,
                    )
                )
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

    # Remove obsolete trajectory asset if a previous run copied it
    stale_map = images_dir / "site_overview_map.png"
    if stale_map.exists():
        stale_map.unlink()

    readme = out_dir / "README.txt"
    readme.write_text(
        "Site Visual Progress Report (client package)\n"
        "============================================\n\n"
        f"PDF: {out_pdf.name}\n"
        "images/  — before/after annotated station photos (bounding boxes only; no masks)\n"
        "assets/  — report logos (header-ready)\n\n"
        "Generated from run AI artefacts without exposing pipeline metrics.\n",
        encoding="utf-8",
    )
    return out_pdf


def main() -> int:
    root = Path(__file__).resolve().parent
    default_run = root.parents[1] / "vpa-pipeline" / "data" / "runs" / "maaksons-gf" / "ai"
    default_out = root
    parser = argparse.ArgumentParser(description="Generate client Change Analysis PDF")
    parser.add_argument("--ai-dir", type=Path, default=default_run)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=root / "report_metadata.json",
        help="Client-editable project/scan metadata JSON",
    )
    parser.add_argument(
        "--template-assets",
        type=Path,
        default=root / "site_report_html" / "assets",
    )
    args = parser.parse_args()
    pdf = build_pdf(
        args.ai_dir,
        args.out_dir,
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
