"""Self-contained HTML report linking NL changes to visual evidence."""

from __future__ import annotations

import html
import re
from pathlib import Path

from vpa_ai.config import Settings
from vpa_ai.models.vqa_result import PairVqaResult, SiteReportResult
from vpa_ai.viz.evidence_crops import EvidenceBundle


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _bullets(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s*", "", line)
        if line:
            lines.append(line)
    return lines or ["None observed."]


def _severity_badge(severity: int) -> str:
    colors = {1: "#6b7280", 2: "#2563eb", 3: "#d97706", 4: "#ea580c", 5: "#dc2626"}
    color = colors.get(severity, "#6b7280")
    return f'<span class="badge" style="background:{color}">Severity {severity}</span>'


def _pair_section(
    vqa: PairVqaResult,
    bundle: EvidenceBundle | None,
    letter: str,
    base_dir: Path,
) -> str:
    pid = html.escape(vqa.pair_id)
    pid_attr = html.escape(vqa.pair_id, quote=True)
    loc = html.escape(vqa.location_description or "—")
    amb = html.escape(vqa.ambiguity_note or "none")
    cats = ", ".join(html.escape(c) for c in vqa.categories) or "none"

    panel_scan1 = '<p class="muted">No evidence image</p>'
    panel_scan2 = '<p class="muted">No evidence image</p>'
    controls = '<p class="muted">No SAM2 masks for this pair.</p>'

    overlays_by_key: dict[tuple[str, int], str] = {}
    if bundle:
        s1 = _rel(bundle.scan1_annotated, base_dir)
        s2 = _rel(bundle.scan2_annotated, base_dir)

        for m in bundle.masks:
            if not m.overlay_path:
                continue
            overlays_by_key[(m.scan, m.index)] = _rel(m.overlay_path, base_dir)

        s1_layers = []
        s2_layers = []
        for (scan, idx), overlay in overlays_by_key.items():
            layer = (
                f'<img src="{overlay}" class="overlay-img hidden" '
                f'data-pair="{pid_attr}" data-scan="{scan}" data-idx="{idx}" alt="mask overlay">'
            )
            if scan == "scan1":
                s1_layers.append(layer)
            else:
                s2_layers.append(layer)

        panel_scan1 = (
            f'<div class="image-layer-wrap">'
            f'<img src="{s1}" alt="scan1 annotated" class="thumb scan1 base-img">'
            f'{"".join(s1_layers)}'
            f"</div>"
            f'<div class="links"><a href="{s1}" target="_blank">View full scan1</a></div>'
        )
        panel_scan2 = (
            f'<div class="image-layer-wrap">'
            f'<img src="{s2}" alt="scan2 annotated" class="thumb scan2 base-img">'
            f'{"".join(s2_layers)}'
            f"</div>"
            f'<div class="links"><a href="{s2}" target="_blank">View full scan2</a></div>'
        )

        if overlays_by_key:
            controls = (
                f'<div class="mask-controls" data-pair="{pid_attr}">'
                f'<button type="button" class="btn mask-master" data-pair="{pid_attr}" data-show="0">Show masks</button>'
                f"<label>Mask opacity "
                f'<input type="range" min="10" max="90" value="55" class="mask-opacity" data-pair="{pid_attr}"></label>'
                f'<span class="help">Click a bbox to focus its mask.</span>'
                f"</div>"
            )

    bbox_items = ""
    for i, bb in enumerate(vqa.bboxes):
        scan_cls = "scan1" if bb.scan == "scan1" else "scan2"
        focus_attr = ""
        if (bb.scan, i) in overlays_by_key:
            focus_attr = f' data-focus="1" data-pair="{pid_attr}" data-scan="{bb.scan}" data-idx="{i}"'
        bbox_items += (
            f'<li class="bbox-item {scan_cls}"{focus_attr}>'
            f"<strong>[{html.escape(bb.scan)}]</strong> {html.escape(bb.label)} — "
            f'{html.escape(bb.description or "—")}'
            f"</li>"
        )
    if not bbox_items:
        bbox_items = "<li>No bounding boxes returned for this pair.</li>"

    def section_list(title: str, text: str) -> str:
        items = "".join(f"<li>{html.escape(x)}</li>" for x in _bullets(text))
        return f"<h4>{title}</h4><ul>{items}</ul>"

    conf = ""
    if vqa.match_confidence is not None:
        conf += f"match_confidence={vqa.match_confidence:.3f} "
    if vqa.vpr_cosim is not None:
        conf += f"vpr_cosim={vqa.vpr_cosim:.3f}"

    return f"""
<section class="pair" id="pair-{pid}">
  <h2>{pid} {html.escape(letter)} {_severity_badge(vqa.severity)}</h2>
  <p class="meta">Location: {loc} · Categories: {cats} · {html.escape(conf.strip())}</p>
  {controls}
  <div class="thumbs">
    <div class="thumb-col">{panel_scan1}</div>
    <div class="thumb-col">{panel_scan2}</div>
  </div>
  <h3>Bounding boxes</h3>
  <ul class="bbox-list">{bbox_items}</ul>
  {section_list("Changes", vqa.changes_summary)}
  {section_list("Materials & equipment", vqa.materials_equipment)}
  {section_list("Issues observed", vqa.issues_observed)}
  <p><strong>Ambiguity:</strong> {amb}</p>
  <p><strong>Numeric evidence:</strong> {html.escape(vqa.numeric_evidence or "—")}</p>
</section>
"""


def generate_html_report(
    result: SiteReportResult,
    vqa_models: list[PairVqaResult],
    evidence_map: dict[str, EvidenceBundle],
    out_path: Path,
    settings: Settings,
) -> Path:
    base_dir = out_path.parent
    letters = {sp.get("pair_id", ""): sp.get("pair_letter", "") for sp in result.sampled_pairs}

    sections = []
    for vqa in vqa_models:
        bundle = evidence_map.get(vqa.pair_id)
        letter = letters.get(vqa.pair_id, "")
        sections.append(_pair_section(vqa, bundle, letter, base_dir))

    title = html.escape(result.title)
    summary = html.escape(result.executive_summary or "")
    md_link = _rel(base_dir / "site_change_report.md", base_dir)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Visual Evidence</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0; background: #f8fafc; color: #111827; }}
header {{ background: #0f172a; color: #f8fafc; padding: 1.25rem 1.5rem; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 1.5rem; }}
.pair {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1.25rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
.meta {{ color: #4b5563; font-size: 0.95rem; }}
.muted {{ color: #6b7280; font-size: 0.92rem; }}
.thumbs {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
.thumb-col {{ flex: 1 1 420px; }}
.image-layer-wrap {{ position: relative; width: 100%; overflow: hidden; border-radius: 8px; }}
.thumb {{ width: 100%; display: block; border-radius: 8px; border: 2px solid #e5e7eb; }}
.thumb.scan1 {{ border-color: #dc2626; }}
.thumb.scan2 {{ border-color: #2563eb; }}
.overlay-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; pointer-events: none; opacity: 0.55; transition: opacity 140ms ease; filter: drop-shadow(0 0 1px rgba(255,255,255,0.7)) drop-shadow(0 0 4px rgba(0,0,0,0.5)); }}
.overlay-img.hidden {{ display: none; }}
.overlay-img.flash {{ animation: flashMask 420ms ease; }}
@keyframes flashMask {{ 0% {{ opacity: 1; }} 100% {{ opacity: var(--mask-opacity, .55); }} }}
.links {{ margin-top: 0.4rem; font-size: 0.9rem; }}
.badge {{ color: #fff; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.8rem; }}
.mask-controls {{ display: flex; gap: 0.9rem; align-items: center; flex-wrap: wrap; margin: 0.8rem 0 0.4rem; padding: 0.6rem 0.7rem; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; }}
.btn {{ cursor: pointer; padding: 0.35rem 0.7rem; border: 1px solid #cbd5e1; background: #fff; border-radius: 6px; }}
.btn.active {{ background: #111827; color: #fff; border-color: #111827; }}
.mask-opacity {{ vertical-align: middle; }}
.help {{ color: #64748b; font-size: 0.85rem; }}
.bbox-list {{ margin-top: 0.5rem; }}
.bbox-item {{ border-left: 4px solid #cbd5e1; padding: 0.45rem 0.55rem; border-radius: 4px; margin-bottom: 0.3rem; cursor: default; transition: background .12s ease; }}
.bbox-item[data-focus="1"] {{ cursor: pointer; }}
.bbox-item.scan1 {{ border-left-color: #dc2626; }}
.bbox-item.scan2 {{ border-left-color: #2563eb; }}
.bbox-item.active {{ background: #eef2ff; }}
h4 {{ margin: 0.75rem 0 0.35rem; }}
ul {{ margin: 0.25rem 0 0.75rem 1.1rem; }}
a {{ color: #2563eb; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>Visual evidence cross-linked to per-pair change analysis. Markdown report: <a href="{md_link}">site_change_report.md</a></p>
</header>
<main>
  <section class="pair">
    <h2>Summary</h2>
    <p>{summary}</p>
    <p><em>{html.escape(settings.scan1_label)} vs {html.escape(settings.scan2_label)}</em></p>
  </section>
  {''.join(sections)}
</main>
<script>
function setPairOpacity(pairId, opacity) {{
  document.querySelectorAll('.overlay-img[data-pair="' + pairId + '"]').forEach(function(el) {{
    el.style.opacity = String(opacity);
    el.style.setProperty('--mask-opacity', String(opacity));
  }});
}}

function showPairMasks(pairId, show, focus) {{
  var selector = '.overlay-img[data-pair="' + pairId + '"]';
  document.querySelectorAll(selector).forEach(function(el) {{
    var ok = true;
    if (focus) {{
      ok = el.dataset.scan === focus.scan && el.dataset.idx === String(focus.idx);
    }}
    if (show && ok) el.classList.remove('hidden');
    else el.classList.add('hidden');
  }});
}}

function flashOverlay(pairId, scan, idx) {{
  var el = document.querySelector('.overlay-img[data-pair="' + pairId + '"][data-scan="' + scan + '"][data-idx="' + idx + '"]');
  if (!el) return;
  el.classList.remove('flash');
  void el.offsetWidth;
  el.classList.add('flash');
}}

document.querySelectorAll('.mask-master').forEach(function(btn) {{
  btn.addEventListener('click', function() {{
    var pairId = btn.dataset.pair;
    var currently = btn.dataset.show === '1';
    var next = !currently;
    btn.dataset.show = next ? '1' : '0';
    btn.textContent = next ? 'Hide masks' : 'Show masks';
    btn.classList.toggle('active', next);
    document.querySelectorAll('.bbox-item[data-pair="' + pairId + '"]').forEach(function(li) {{
      li.classList.remove('active');
    }});
    showPairMasks(pairId, next, null);
  }});
}});

document.querySelectorAll('.mask-opacity').forEach(function(slider) {{
  slider.addEventListener('input', function() {{
    setPairOpacity(slider.dataset.pair, Number(slider.value) / 100);
  }});
  setPairOpacity(slider.dataset.pair, Number(slider.value) / 100);
}});

document.querySelectorAll('.bbox-item[data-focus="1"]').forEach(function(item) {{
  item.addEventListener('click', function() {{
    var pairId = item.dataset.pair;
    var scan = item.dataset.scan;
    var idx = item.dataset.idx;
    var btn = document.querySelector('.mask-master[data-pair="' + pairId + '"]');
    if (btn) {{
      btn.dataset.show = '1';
      btn.textContent = 'Hide masks';
      btn.classList.add('active');
    }}
    document.querySelectorAll('.bbox-item[data-pair="' + pairId + '"]').forEach(function(li) {{
      li.classList.remove('active');
    }});
    item.classList.add('active');
    showPairMasks(pairId, true, {{scan: scan, idx: idx}});
    flashOverlay(pairId, scan, idx);
  }});
}});
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
