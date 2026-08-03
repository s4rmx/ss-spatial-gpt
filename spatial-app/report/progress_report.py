"""Progress-analysis HTML + PDF from a workplan assessment payload."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def generate_progress_html(assessment: dict[str, Any], out_path: Path) -> Path:
    run_id = _esc(assessment.get("run_id") or "")
    overall = int(assessment.get("overall_pct") or 0)
    scan = _esc(assessment.get("scan_date") or "—")
    summary = _esc(assessment.get("summary") or "")
    drivers = assessment.get("drivers") or []
    gaps = assessment.get("gaps") or []
    milestones = assessment.get("milestones") or []

    driver_li = "".join(f"<li>{_esc(d)}</li>" for d in drivers) or "<li>None listed</li>"
    gap_li = "".join(f"<li>{_esc(g)}</li>" for g in gaps) or "<li>None listed</li>"

    rows = []
    for m in milestones:
        if not isinstance(m, dict):
            continue
        pct = int(m.get("progress_pct") or 0)
        crit = m.get("criteria_results") or []
        crit_html = ""
        if crit:
            items = []
            for c in crit[:8]:
                if not isinstance(c, dict):
                    continue
                items.append(
                    f"<li><b>{_esc(c.get('verdict'))}</b> — {_esc(c.get('criterion'))}"
                    f"{(' · ' + _esc(c.get('note'))) if c.get('note') else ''}</li>"
                )
            crit_html = f"<ul class='crit'>{''.join(items)}</ul>" if items else ""
        evid = m.get("evidence") or []
        evid_html = ""
        if evid:
            evid_html = "<div class='evid'>" + " · ".join(_esc(e) for e in evid[:5]) + "</div>"
        rows.append(
            f"""
            <div class="ms">
              <div class="ms-head">
                <strong>{_esc(m.get('name'))}</strong>
                <span class="badge">{_esc(m.get('status'))}</span>
                <span class="pct">{pct}%</span>
              </div>
              <div class="bar"><div class="fill" style="width:{pct}%"></div></div>
              <p class="why">{_esc(m.get('rationale'))}</p>
              {crit_html}
              {evid_html}
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Progress analysis — {run_id}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0f1117; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ font-size:1.35rem; margin:0 0 4px; }}
  .meta {{ color:#94a3b8; font-size:0.85rem; margin-bottom:16px; }}
  .overall {{ font-size:2.5rem; font-weight:700; color:#34d399; }}
  .obar {{ height:14px; background:#1e293b; border-radius:999px; overflow:hidden; margin:8px 0 20px; }}
  .ofill {{ height:100%; background:#34d399; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:20px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:14px; }}
  .card h2 {{ font-size:0.9rem; margin:0 0 8px; color:#94a3b8; }}
  ul {{ margin:0; padding-left:1.1rem; font-size:0.9rem; }}
  .ms {{ border:1px solid #334155; border-radius:10px; padding:12px; margin-bottom:10px; background:#111827; }}
  .ms-head {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .badge {{ font-size:0.7rem; background:#334155; padding:2px 8px; border-radius:999px; }}
  .pct {{ margin-left:auto; color:#34d399; font-weight:600; }}
  .bar {{ height:6px; background:#1e293b; border-radius:999px; overflow:hidden; margin:8px 0; }}
  .fill {{ height:100%; background:#34d399; }}
  .why {{ font-size:0.85rem; color:#cbd5e1; margin:6px 0; }}
  .crit {{ font-size:0.8rem; color:#94a3b8; }}
  .evid {{ font-size:0.75rem; color:#64748b; margin-top:4px; }}
  @media (max-width:720px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
  <h1>Progress analysis</h1>
  <div class="meta">Run {run_id} · Scan {scan} ·
    {int(assessment.get('completed_count') or 0)} completed ·
    {int(assessment.get('at_risk_count') or 0)} at risk ·
    {int(assessment.get('not_observed_count') or 0)} not observed
  </div>
  <div class="overall">{overall}%</div>
  <div class="obar"><div class="ofill" style="width:{overall}%"></div></div>
  <p>{summary}</p>
  <div class="grid">
    <div class="card"><h2>What supports this %</h2><ul>{driver_li}</ul></div>
    <div class="card"><h2>Gaps / not observed</h2><ul>{gap_li}</ul></div>
  </div>
  <h2 style="font-size:1rem;margin:0 0 10px">Milestones</h2>
  {''.join(rows)}
</body>
</html>
"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_progress_pdf(assessment: dict[str, Any], out_path: Path) -> Path:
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
    title = ParagraphStyle("PTitle", parent=styles["Title"], fontSize=16, alignment=TA_LEFT, spaceAfter=8)
    h2 = ParagraphStyle("PH2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("PBody", parent=styles["BodyText"], fontSize=9, leading=12, spaceAfter=3)
    small = ParagraphStyle(
        "PSmall", parent=styles["BodyText"], fontSize=8, leading=10,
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
    run_id = assessment.get("run_id") or ""
    overall = int(assessment.get("overall_pct") or 0)
    story.append(Paragraph(esc(f"Progress analysis — {run_id}"), title))
    story.append(
        Paragraph(
            f"Scan date: {esc(assessment.get('scan_date') or '—')} · "
            f"Overall: <b>{overall}%</b> · "
            f"Completed: {int(assessment.get('completed_count') or 0)} · "
            f"At risk: {int(assessment.get('at_risk_count') or 0)} · "
            f"Not observed: {int(assessment.get('not_observed_count') or 0)}",
            small,
        )
    )
    story.append(Spacer(1, 6))
    if assessment.get("summary"):
        story.append(Paragraph(esc(assessment["summary"]), body))

    drivers = assessment.get("drivers") or []
    gaps = assessment.get("gaps") or []
    if drivers:
        story.append(Paragraph("What supports this %", h2))
        for d in drivers:
            story.append(Paragraph(f"• {esc(d)}", body))
    if gaps:
        story.append(Paragraph("Gaps / not observed", h2))
        for g in gaps:
            story.append(Paragraph(f"• {esc(g)}", body))

    story.append(Paragraph("Milestones", h2))
    for m in assessment.get("milestones") or []:
        if not isinstance(m, dict):
            continue
        pct = int(m.get("progress_pct") or 0)
        story.append(
            Paragraph(
                f"<b>{esc(m.get('name'))}</b> — {esc(m.get('status'))} — {pct}%",
                body,
            )
        )
        if m.get("rationale"):
            story.append(Paragraph(esc(m["rationale"]), small))
        for c in (m.get("criteria_results") or [])[:6]:
            if isinstance(c, dict):
                story.append(
                    Paragraph(
                        f"&nbsp;&nbsp;[{esc(c.get('verdict'))}] {esc(c.get('criterion'))}",
                        small,
                    )
                )
        story.append(Spacer(1, 4))

    doc.build(story)
    return out_path
