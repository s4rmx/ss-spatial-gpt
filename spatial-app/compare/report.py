"""Change-analysis HTML + PDF from a comparison payload."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def generate_change_html(analysis: dict[str, Any], out_path: Path) -> Path:
    earlier = _esc(analysis.get("earlier_run_id") or "")
    later = _esc(analysis.get("later_run_id") or "")
    sa = _esc(analysis.get("earlier_scan_date") or "—")
    sb = _esc(analysis.get("later_scan_date") or "—")
    summary = _esc(analysis.get("summary") or "")
    sev = int(analysis.get("severity_delta") or 0)
    added = analysis.get("added") or []
    removed = analysis.get("removed") or []
    increased = analysis.get("increased_activity") or []
    changes = analysis.get("key_changes") or []

    def ul(items: list[Any]) -> str:
        if not items:
            return "<li>None listed</li>"
        return "".join(f"<li>{_esc(x)}</li>" for x in items)

    rows = []
    for c in changes:
        if not isinstance(c, dict):
            continue
        rows.append(
            f"""
            <div class="ch">
              <div class="ch-head">
                <span class="badge">{_esc(c.get('category'))}</span>
                <span class="dir">{_esc(c.get('direction'))}</span>
                <strong>{_esc(c.get('title'))}</strong>
              </div>
              <p class="detail">{_esc(c.get('detail'))}</p>
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Change analysis — {earlier} vs {later}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0f1117; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ font-size:1.35rem; margin:0 0 4px; }}
  .meta {{ color:#94a3b8; font-size:0.85rem; margin-bottom:16px; }}
  .sev {{ font-size:1.1rem; font-weight:600; color:#fbbf24; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; margin:16px 0 20px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:14px; }}
  .card h2 {{ font-size:0.9rem; margin:0 0 8px; color:#94a3b8; }}
  ul {{ margin:0; padding-left:1.1rem; font-size:0.9rem; }}
  .ch {{ border:1px solid #334155; border-radius:10px; padding:12px; margin-bottom:10px; background:#111827; }}
  .ch-head {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .badge {{ font-size:0.7rem; background:#334155; padding:2px 8px; border-radius:999px; }}
  .dir {{ font-size:0.7rem; background:#312e81; color:#c7d2fe; padding:2px 8px; border-radius:999px; }}
  .detail {{ font-size:0.85rem; color:#cbd5e1; margin:6px 0 0; }}
  @media (max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
  <h1>Change analysis</h1>
  <div class="meta">Earlier {earlier} · {sa} → Later {later} · {sb}</div>
  <div class="sev">Severity delta: {sev:+d}</div>
  <p>{summary}</p>
  <div class="grid">
    <div class="card"><h2>Added</h2><ul>{ul(added)}</ul></div>
    <div class="card"><h2>Removed</h2><ul>{ul(removed)}</ul></div>
    <div class="card"><h2>Increased activity</h2><ul>{ul(increased)}</ul></div>
  </div>
  <h2 style="font-size:1rem;margin:0 0 10px">Key changes</h2>
  {''.join(rows) or '<p class="meta">No key changes listed.</p>'}
</body>
</html>
"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_change_pdf(analysis: dict[str, Any], out_path: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    def esc(t: Any) -> str:
        return (
            str(t or "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title = ParagraphStyle("CTitle", parent=styles["Title"], fontSize=16, alignment=TA_LEFT, spaceAfter=8)
    h2 = ParagraphStyle("CH2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("CBody", parent=styles["BodyText"], fontSize=9, leading=12, spaceAfter=3)
    small = ParagraphStyle(
        "CSmall", parent=styles["BodyText"], fontSize=8, leading=10,
        textColor=colors.HexColor("#475569"),
    )

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    story: list = []
    earlier = analysis.get("earlier_run_id") or ""
    later = analysis.get("later_run_id") or ""
    sev = int(analysis.get("severity_delta") or 0)
    story.append(Paragraph(esc(f"Change analysis — {earlier} → {later}"), title))
    story.append(
        Paragraph(
            f"Earlier scan: {esc(analysis.get('earlier_scan_date') or '—')} · "
            f"Later scan: {esc(analysis.get('later_scan_date') or '—')} · "
            f"Severity delta: <b>{sev:+d}</b>",
            small,
        )
    )
    story.append(Spacer(1, 6))
    if analysis.get("summary"):
        story.append(Paragraph(esc(analysis["summary"]), body))

    for label, key in (
        ("Added", "added"),
        ("Removed", "removed"),
        ("Increased activity", "increased_activity"),
    ):
        items = analysis.get(key) or []
        if not items:
            continue
        story.append(Paragraph(label, h2))
        for item in items:
            story.append(Paragraph(f"• {esc(item)}", body))

    story.append(Paragraph("Key changes", h2))
    for c in analysis.get("key_changes") or []:
        if not isinstance(c, dict):
            continue
        story.append(
            Paragraph(
                f"<b>{esc(c.get('title'))}</b> — {esc(c.get('category'))} · {esc(c.get('direction'))}",
                body,
            )
        )
        if c.get("detail"):
            story.append(Paragraph(esc(c["detail"]), small))
        story.append(Spacer(1, 4))

    doc.build(story)
    return out_path


def persist_change_artifacts(cmp_dir: Path, analysis: dict[str, Any]) -> dict[str, Any]:
    cmp_dir = Path(cmp_dir)
    cmp_dir.mkdir(parents=True, exist_ok=True)
    html_path = cmp_dir / "change_analysis.html"
    pdf_path = cmp_dir / "change_analysis.pdf"
    generate_change_html(analysis, html_path)
    analysis = dict(analysis)
    try:
        generate_change_pdf(analysis, pdf_path)
        analysis["pdf_ready"] = True
    except Exception as exc:  # noqa: BLE001
        analysis["pdf_ready"] = False
        analysis["pdf_error"] = str(exc)
    analysis["html_ready"] = True
    return analysis
