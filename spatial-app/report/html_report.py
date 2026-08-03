"""
Self-contained interactive HTML site report.

Scene understanding only: per-station annotated frames (+ optional SAM2 masks)
and the synthesised site narrative. Prior chat detections / instance tracking are
intentionally excluded — those belong to the Detection tab, not the site report.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any


def _rel(path: Path, base: Path) -> str:
    """Relative URL from the HTML file's directory to an asset (posix), with mtime cache-bust."""
    rel = Path(os.path.relpath(path.resolve(), start=base.resolve())).as_posix()
    try:
        return f"{rel}?v={int(path.stat().st_mtime)}"
    except OSError:
        return rel


def _bullets(text: str) -> list[str]:
    lines = []
    for line in (text or "").splitlines():
        line = re.sub(r"^[-*•]\s*", "", line.strip())
        if line:
            lines.append(line)
    return lines or ["None observed."]


def _severity_badge(severity: int) -> str:
    colors = {1: "#6b7280", 2: "#2563eb", 3: "#d97706", 4: "#ea580c", 5: "#dc2626"}
    color = colors.get(int(severity), "#6b7280")
    return f'<span class="badge" style="background:{color}">Severity {severity}</span>'


def _inline_md(text: str) -> str:
    """Escape HTML then apply bold/italic inline markdown."""
    s = html.escape(text)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return s


def _markdown_to_html(md: str) -> str:
    """
    Lightweight Markdown → HTML for Gemini site reports.

    Handles headings, hr, bullets, numbered lists, bold/italic — enough for the
    synthesis output without adding a markdown dependency.
    """
    text = (md or "").replace("\r\n", "\n").strip()
    if not text:
        return "<p>No site report generated.</p>"

    lines = text.split("\n")
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        if not stripped:
            _close_lists()
            i += 1
            continue

        if re.fullmatch(r"-{3,}|_{3,}|\*{3,}", stripped):
            _close_lists()
            out.append("<hr>")
            i += 1
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            _close_lists()
            level = min(len(heading.group(1)), 6)
            # Map ### / #### into readable report hierarchy under the section h2
            tag = {1: "h3", 2: "h3", 3: "h3", 4: "h4", 5: "h5", 6: "h5"}.get(level, "h4")
            out.append(f"<{tag}>{_inline_md(heading.group(2).strip())}</{tag}>")
            i += 1
            continue

        bullet = re.match(r"^(\s*)([-*•])\s+(.*)$", line)
        if bullet:
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            indent = len(bullet.group(1).replace("\t", "    "))
            cls = ' class="nested"' if indent >= 2 else ""
            out.append(f"<li{cls}>{_inline_md(bullet.group(3).strip())}</li>")
            i += 1
            continue

        numbered = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
        if numbered:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md(numbered.group(3).strip())}</li>")
            i += 1
            continue

        _close_lists()
        out.append(f"<p>{_inline_md(stripped)}</p>")
        i += 1

    _close_lists()
    return "\n".join(out)


_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e2e8f0; }
.header { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
  padding: 2rem; border-bottom: 1px solid #334155; }
.header h1 { font-size: 1.8rem; color: #f8fafc; }
.header .meta { color: #94a3b8; margin-top: 0.5rem; font-size: 0.9rem; }
.summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px,1fr));
  gap: 1rem; padding: 1.5rem; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 0.75rem; padding: 1.2rem; }
.card .val { font-size: 2rem; font-weight: 700; color: #38bdf8; }
.card .lbl { font-size: 0.85rem; color: #94a3b8; margin-top: 0.3rem; }
.section { padding: 1.5rem; border-top: 1px solid #1e293b; }
.section h2 { font-size: 1.3rem; color: #f1f5f9; margin-bottom: 1rem; }
.section h3 { font-size: 1rem; color: #cbd5e1; margin-bottom: 0.75rem; }
.instance-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px,1fr)); gap: 1rem; }
.instance-card { background: #1e293b; border: 1px solid #334155; border-radius: 0.75rem;
  overflow: hidden; }
.instance-card .img-wrap { position: relative; }
.instance-card .base-img { width: 100%; display: block; }
.instance-card .overlay-img { position: absolute; top:0; left:0; width:100%; pointer-events:none; }
.hidden { opacity: 0; }
.instance-card .info { padding: 0.9rem; }
.instance-card .iid { font-weight: 600; color: #38bdf8; }
.instance-card .det-count { color: #94a3b8; font-size: 0.8rem; }
.station-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px,1fr)); gap: 1rem; }
.station-card { background: #1e293b; border: 1px solid #334155; border-radius: 0.75rem;
  overflow: hidden; }
.station-card .img-wrap { position: relative; }
.station-card .base-img { width: 100%; display: block; }
.station-card .overlay-img { position: absolute; top:0; left:0; width:100%; pointer-events:none; }
.station-card .info { padding: 1rem; }
.station-card .sid { font-weight: 600; color: #a78bfa; }
.station-card .bullets { list-style: disc; padding-left: 1.2rem; color: #cbd5e1;
  font-size: 0.85rem; margin-top: 0.4rem; }
.badge { display: inline-block; color: #fff; font-size: 0.75rem; font-weight: 600;
  padding: 2px 8px; border-radius: 9999px; margin-right: 0.4rem; }
.mask-toggle-btn { background: #334155; color: #e2e8f0; border: none; border-radius: 0.4rem;
  padding: 0.3rem 0.7rem; cursor: pointer; font-size: 0.8rem; margin-top: 0.5rem; }
.site-report { background: #1e293b; border: 1px solid #334155; border-radius: 0.75rem;
  padding: 1.5rem; font-size: 0.95rem; color: #cbd5e1; line-height: 1.65; }
.site-report h3 { font-size: 1.15rem; color: #f8fafc; margin: 1.1rem 0 0.55rem; }
.site-report h4 { font-size: 1.02rem; color: #e2e8f0; margin: 0.95rem 0 0.4rem; }
.site-report h5 { font-size: 0.95rem; color: #cbd5e1; margin: 0.8rem 0 0.35rem; }
.site-report p { margin: 0.45rem 0 0.7rem; }
.site-report ul, .site-report ol { margin: 0.35rem 0 0.85rem; padding-left: 1.35rem; }
.site-report li { margin: 0.25rem 0; }
.site-report li.nested { margin-left: 0.6rem; list-style-type: circle; }
.site-report hr { border: none; border-top: 1px solid #334155; margin: 1rem 0; }
.site-report strong { color: #f1f5f9; font-weight: 600; }
.site-report code { background: #0f172a; padding: 0.1rem 0.35rem; border-radius: 0.25rem;
  font-size: 0.85em; }
.coverage-bar { height: 8px; background: #334155; border-radius: 4px; margin: 0.5rem 0; }
.coverage-fill { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #38bdf8, #818cf8); }
"""

_JS = """
function toggleMasks(cardId) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const overlays = card.querySelectorAll('.overlay-img');
  const btn = card.querySelector('.mask-toggle-btn');
  const anyVisible = Array.from(overlays).some(o => !o.classList.contains('hidden'));
  overlays.forEach(o => o.classList.toggle('hidden', anyVisible));
  if (btn) btn.textContent = anyVisible ? 'Show masks' : 'Hide masks';
}
"""


def _instance_section(instances_payload: dict[str, Any], evidence_dir: Path | None, base_dir: Path) -> str:
    instances = instances_payload.get("instances") or []
    totals = instances_payload.get("totals") or {}
    if not instances:
        return '<p style="color:#94a3b8">No instances tracked for this run.</p>'

    cards: list[str] = []
    for inst in instances:
        iid = html.escape(str(inst.get("instance_id") or ""))
        display = html.escape(str(inst.get("display_name") or iid))
        det_count = int(inst.get("detection_count") or 0)
        best = inst.get("best") or {}
        frame_name = best.get("frame", "")
        conf = best.get("confidence")
        conf_str = f"{conf:.2f}" if conf else "?"

        img_src = ""
        overlay_src = ""
        card_id = f"inst_{iid.replace(' ', '_')}"

        if evidence_dir and (evidence_dir / iid).exists():
            ann = evidence_dir / iid / "annotated.jpg"
            ov = evidence_dir / iid / "masks" / "mask_0_overlay.png"
            if ann.exists():
                img_src = _rel(ann, base_dir)
            if ov.exists():
                overlay_src = _rel(ov, base_dir)

        img_html = ""
        if img_src:
            overlay_html = (
                f'<img src="{overlay_src}" class="overlay-img hidden" alt="mask overlay">'
                if overlay_src else ""
            )
            img_html = (
                f'<div class="img-wrap">'
                f'<img src="{img_src}" class="base-img" alt="{display}">'
                f'{overlay_html}'
                f'</div>'
            )
            mask_btn = (
                f'<button class="mask-toggle-btn" onclick="toggleMasks(\'{card_id}\')">Show masks</button>'
                if overlay_src else ""
            )
        else:
            mask_btn = ""

        cards.append(
            f'<div class="instance-card" id="{card_id}">'
            f'{img_html}'
            f'<div class="info">'
            f'<div class="iid">{display}</div>'
            f'<div class="det-count">Detections: {det_count} &bull; Best conf: {conf_str}</div>'
            f'<div class="det-count" style="margin-top:0.2rem">Best frame: {html.escape(frame_name)}</div>'
            f'{mask_btn}'
            f'</div>'
            f'</div>'
        )

    by_cat = totals.get("by_category") or {}
    cat_summary = " &bull; ".join(
        f'<strong>{html.escape(cat)}</strong>: {cnt}' for cat, cnt in sorted(by_cat.items())
    )

    return f"""
<p style="color:#94a3b8; margin-bottom:1rem">{cat_summary}</p>
<div class="instance-grid">{''.join(cards)}</div>
"""


def _station_section(station_analyses: list[dict[str, Any]], evidence_dir: Path | None, base_dir: Path) -> str:
    if not station_analyses:
        return '<p style="color:#94a3b8">No scene understanding data for this run.</p>'

    cards: list[str] = []
    for analysis in station_analyses:
        sid = str(analysis.get("station_id") or "?")
        frame_name = html.escape(str(analysis.get("frame_name") or ""))
        wf = float(analysis.get("walk_fraction") or 0.0)
        severity = int(analysis.get("severity") or 1)
        location = html.escape(str(analysis.get("location") or ""))
        activities = _bullets(str(analysis.get("activities") or ""))
        equipment = _bullets(str(analysis.get("equipment") or ""))
        issues = _bullets(str(analysis.get("issues") or ""))
        objects = html.escape(str(analysis.get("objects_present") or ""))
        card_id = f"station_{html.escape(sid)}"

        img_src = ""
        overlays: list[str] = []
        if evidence_dir and (evidence_dir / sid).exists():
            ann = evidence_dir / sid / "annotated.jpg"
            masks_dir = evidence_dir / sid / "masks"
            if ann.exists():
                img_src = _rel(ann, base_dir)
            if masks_dir.is_dir():
                for ov in sorted(masks_dir.glob("*_overlay.png")):
                    overlays.append(_rel(ov, base_dir))

        img_html = ""
        if img_src:
            ov_imgs = "".join(
                f'<img src="{ov}" class="overlay-img hidden" alt="mask">' for ov in overlays
            )
            mask_btn = (
                f'<button class="mask-toggle-btn" onclick="toggleMasks(\'{card_id}\')">Show masks</button>'
                if overlays else ""
            )
            img_html = (
                f'<div class="img-wrap">'
                f'<img src="{img_src}" class="base-img" alt="{sid}">'
                f'{ov_imgs}'
                f'</div>'
                f'{mask_btn}'
            )

        act_li = "".join(f'<li>{html.escape(b)}</li>' for b in activities[:4])
        eq_li = "".join(f'<li>{html.escape(b)}</li>' for b in equipment[:3])
        iss_li = "".join(f'<li style="color:#fca5a5">{html.escape(b)}</li>' for b in issues[:2])

        cards.append(
            f'<div class="station-card" id="{card_id}">'
            f'{img_html}'
            f'<div class="info">'
            f'<div class="sid">{html.escape(sid)}</div>'
            f'<div style="color:#94a3b8; font-size:0.8rem">Walk: {wf:.0%} &bull; {frame_name}</div>'
            f'<div class="coverage-bar"><div class="coverage-fill" style="width:{wf*100:.0f}%"></div></div>'
            f'{_severity_badge(severity)}'
            f'<p style="color:#94a3b8;font-size:0.8rem;margin-top:0.4rem">{objects[:120]}</p>'
            f'<h3 style="margin-top:0.6rem">Activities</h3><ul class="bullets">{act_li}</ul>'
            f'<h3 style="margin-top:0.6rem">Equipment</h3><ul class="bullets">{eq_li}</ul>'
            f'{"<h3 style=\'margin-top:0.6rem\'>Issues</h3><ul class=\'bullets\'>" + iss_li + "</ul>" if iss_li else ""}'
            f'<p style="color:#94a3b8;font-size:0.8rem;margin-top:0.5rem">{location}</p>'
            f'</div>'
            f'</div>'
        )

    return f'<div class="station-grid">{"".join(cards)}</div>'


def generate_html_report(
    run_result: dict[str, Any],
    station_analyses: list[dict[str, Any]],
    site_synthesis: dict[str, Any],
    run_dir: Path,
    *,
    evidence_dir: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """
    Generate the interactive HTML report for a completed run.

    run_result: the dict from orchestrator.run_pipeline()
    station_analyses: list of dicts from frame_analyzer.analyse_all_stations()
    site_synthesis: dict from site_synthesizer.synthesise_site_report()
    """
    out = out_path or run_dir / "report" / "site_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out.parent

    n_frames = int(run_result.get("total_frames") or 0)
    n_stations = int(site_synthesis.get("n_stations") or len(station_analyses) or 0)
    coverage = float(site_synthesis.get("coverage_fraction") or 0.0)
    run_id = html.escape(str(run_result.get("run_id") or run_dir.name))
    stella_source = html.escape(str(run_result.get("stella_source") or site_synthesis.get("stella_source") or ""))

    station_html = _station_section(station_analyses, evidence_dir, base_dir)
    report_html = _markdown_to_html(str(site_synthesis.get("report_text") or ""))

    content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spatial GPT Report — {run_id}</title>
<base href="/outputs/{run_dir.name}/report/">
<style>{_CSS}</style>
</head>
<body>

<div class="header">
  <h1>Spatial GPT Report</h1>
  <div class="meta">
    Run: <strong>{run_id}</strong> &bull;
    Trajectory: <strong>{stella_source or "n/a"}</strong> &bull;
    Stations sampled along walk for this report only
  </div>
</div>

<div class="summary-cards">
  <div class="card"><div class="val">{n_stations}</div><div class="lbl">Scene Stations</div></div>
  <div class="card"><div class="val">{n_frames}</div><div class="lbl">Total Frames</div></div>
  <div class="card"><div class="val">{coverage:.0%}</div><div class="lbl">Path Span</div></div>
</div>

<div class="section">
  <h2>Scene Understanding — Station Analyses</h2>
  <p style="color:#94a3b8;margin-bottom:1rem;font-size:0.9rem">
    Stations are sampled along the camera trajectory for this site-report request.
    Prior object-count / locate detections are not included here.
  </p>
  {station_html}
</div>

<div class="section">
  <h2>Site Report</h2>
  <div class="site-report">{report_html}</div>
</div>

<script>{_JS}</script>
</body>
</html>"""

    out.write_text(content, encoding="utf-8")
    return out
