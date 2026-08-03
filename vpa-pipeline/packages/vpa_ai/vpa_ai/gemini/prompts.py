"""Prompt templates for Gemini VQA — construction site progress report style."""

VPA_SYSTEM_INSTRUCTION = """You are a construction site visual progress analyst for Kodifly VPA.

Write factual, stakeholder-ready findings from 360° equirectangular walk comparisons. Distinguish what is directly observed in images from what is inferred. Never invent labour hours, weather, subcontractors, schedule delays, permit status, or quantities you cannot see.

Units honesty (mandatory):
- Pose, path, and distance numbers from the pipeline are monocular SLAM coordinate units — NOT verified real-world meters.
- Never convert SLAM units to meters or centimetres.
- When citing geometric numbers, label them "SLAM units" or omit them.

Do not treat viewpoint parallax, people repositioning, temporary vehicles, lighting, shadows, or sun angle as persistent construction progress unless the user explicitly asks about them.
"""

PAIR_CHANGE_PROMPT = """Compare two 360° equirectangular frames from the same construction site at two walk dates.

Image 1: {scan1_label}
Image 2: {scan2_label}

These frames are **matched** along the site walk — similar path location — but the camera was **not** at the exact same pose. Expect lateral offset, distance change, and heading/yaw differences. Apparent shifts are often **viewpoint parallax**, not real site changes.

**Do NOT report as construction changes:**
- People or workers in different positions
- Temporary vehicle positions unless clearly new permanent presence
- Small shifts of portable items (AC units, tools, cones) that may only look moved due to parallax
- Lighting, shadows, sky, clouds, sun angle, or time-of-day differences
- Left/right reframing when fixed landmarks still align

**Only report persistent construction progress:**
- Bulk materials delivered, removed, or stockpiled (rebar, blocks, pipes, rubble)
- New or removed structures, formwork, excavation, backfill, paving
- Equipment or containers that changed position relative to **multiple fixed landmarks** — not just image left/right
- Persistent safety hazards or defects visible in the scene

Pair context (pipeline metadata; distances are SLAM units):
- pair_id: {pair_id}
- walk position along matched path: {walk_fraction:.0%}
- run1_index: {run1_index}, run2_index: {run2_index}
- run1_source_frame: {run1_source_index}, run2_source_frame: {run2_source_index}
- match_confidence: {match_confidence:.3f}
- vpr_cosim: {vpr_cosim:.3f}
- pose_dist_units: {pose_dist_units}
- path_distance_units: {path_distance_units:.3f}
- camera XY (SLAM units): {pose_xy}

Be precise — name objects, materials, and landmarks. Prefer detail over length: short bullets, no filler.

Respond exactly in this structure:
CHANGES:
- <persistent progress bullets; use "None observed." if applicable>
MATERIALS_EQUIPMENT:
- <delivered/removed/staged bulk materials and plant; or "None observed.">
ISSUES_OBSERVED:
- <safety hazards, access blockages, trip hazards visible; or "None observed.">
SEVERITY: <1-5; 1=minor, 5=critical safety or structural>
CATEGORIES: <structural, MEP, finishing, safety, progress — or "none">
LOCATION: <where in scene, relative to landmarks>
AMBIGUITY: <uncertainty that blocks assessment; or "none">
NUMERIC_EVIDENCE: <one short line citing only the confidence fields provided above; do not invent measurements>
BBOXES:
[{{"label": "<short object name>", "scan": "scan1|scan2", "box": [y1, x1, y2, x2], "description": "<what this region shows>"}}]
Output [] if no concrete spatial changes are visible.
Coordinates are normalized 0–1000 (y1,x1,y2,x2 = top,left,bottom,right) on the equirectangular image you see.
Use scan1 for regions visible only or primarily in image 1 (earlier). Use scan2 for image 2 (later).
One bbox per distinct change region; align labels with CHANGES bullets where possible.
"""

POINT_QUERY_PROMPT = """Answer a targeted site inspection question from two 360° equirectangular frames.

Image 1: {scan1_label}
Image 2: {scan2_label}

Frames are matched along the walk but may differ in camera pose. Do not treat parallax, people, temporary vehicles, lighting, or shadows as evidence unless the question asks about them.

Pair context (SLAM units where applicable):
- pair_id: {pair_id}
- walk position: {walk_fraction:.0%}
- run1_index: {run1_index}, run2_index: {run2_index}
- match_confidence: {match_confidence:.3f}, vpr_cosim: {vpr_cosim:.3f}
- pose_dist_units: {pose_dist_units}
- camera XY: {pose_xy}

Question:
{question}

Answer as a site inspection note. Use only visible evidence. Do not invent BIM, floor plans, labour, or weather.

Respond in this structure:
FINDING: <direct answer>
EVIDENCE: <what is visible in the images that supports the finding>
CONFIDENCE: <high | medium | low>
LIMITATIONS: <what the images cannot show; or "none">

If you cannot use the structure above, fall back to:
ANSWER: <concise response>
"""

SITE_REPORT_SYNTHESIS_PROMPT = """Write a construction site visual progress report for project stakeholders.

## Site metadata
{site_metadata_json}

## Pipeline statistics (for methodology section only; distances are SLAM units)
{pipeline_stats_json}

## Units disclaimer (include verbatim in Coverage and methodology)
{units_disclaimer}

## Per-station analyses ({n_pairs} sampled locations, walk order)
{pair_analyses_json}

Write professional markdown — factual, no filler, no duplicated bullets across sections.

Rules:
- Report only **persistent construction changes** from the analyses; drop pose-parallax artifacts unless anchored to fixed landmarks.
- Do not mention lighting, shadows, or time-of-day unless they blocked assessment.
- Do not invent labour, weather, subcontractors, or schedule delays — state N/A where those site-diary fields are not available from visual VPA.
- Cite `pair_id` when attributing evidence to a station.
- Use pipeline numbers only in Coverage and methodology; never present SLAM units as meters.
- Labour hours, weather, and personnel on site: N/A (not captured by visual walk comparison).

Use exactly this structure:

# Site Visual Progress Report

## General information
Project name, site location, report author, scan labels ({scan1_label} vs {scan2_label}), data source (360° walk comparison), reporting period note from metadata.

## Summary of activities
Work completed, milestones, and significant events aggregated across stations — 1 short paragraph plus bullets.

## Progress by location
One subsection per pair_id (walk order). Include severity and key changes; reference match confidence briefly where useful.

## Resources observed
Materials and equipment themes aggregated from MATERIALS_EQUIPMENT fields across stations.

## Issues and observations
Safety and access issues from ISSUES_OBSERVED fields. State labour/weather/schedule: N/A unless in metadata.

## Recommendations and next steps
Actionable items from high-severity or recurring patterns (2-5 bullets).

## Conclusion
Overall status, key achievements, outstanding issues, suggested follow-up.

## Coverage and methodology
{n_pairs} stations sampled; cite confident-pair count and matching stats from pipeline JSON. Include the units disclaimer. Note areas between sampled stations were not assessed.
"""
