"""Prompts for single-scan site understanding (no change detection — single-image inventory)."""

SITE_UNDERSTANDING_SYSTEM = """You are an expert construction site analyst. You are reviewing 360° panoramic images from a single site scan to create a comprehensive site understanding report.

Your analysis should be thorough, practical, and evidence-based. Focus on what is objectively visible in the image.
Do not make assumptions about what is not visible."""

FRAME_ANALYSIS_PROMPT = """Analyse this construction site 360° panoramic image and provide a structured site inventory.

Station context:
- Station ID: {station_id}
- Walk fraction: {walk_fraction:.1%} through site scan
- Estimated location: {location_hint}

Provide your response in EXACTLY this format:

OBJECTS_PRESENT:
<comma-separated list of main objects/equipment/materials visible>

ACTIVITIES:
<bullet list of ongoing activities or work in progress>

EQUIPMENT:
<bullet list of plant, machinery, and tools visible>

MATERIALS:
<bullet list of construction materials, stockpiles, finished elements>

SITE_CONDITIONS:
<observations on site safety, organisation, cleanliness, access>

ISSUES:
<any safety concerns, equipment damage, material mismanagement, or notable anomalies>

SEVERITY: <1-5 where 1=nothing notable, 5=critical issue>

LOCATION:
<describe where in the site this view is from based on visible landmarks>

BBOXES:
[{{"label": "object_name", "box": [ymin, xmin, ymax, xmax], "description": "brief note"}}]
<use 0-1000 normalized coordinates, top/left/bottom/right order>
<include the 3-5 most important objects with bboxes; empty array if nothing notable>
"""

SITE_SYNTHESIS_PROMPT = """You are an expert construction site analyst. Below are structured analyses from {n_stations} locations across a single site scan.

Site metadata:
{site_metadata_json}

Per-station analyses:
{station_analyses_json}

Write a comprehensive, well-structured site report covering:

1. EXECUTIVE SUMMARY (2-3 sentences)

2. SITE ACTIVITY OVERVIEW
   - Primary work activities observed
   - Progress indicators

3. EQUIPMENT & PLANT INVENTORY
   - List all distinct equipment types observed, with approximate counts
   - Notable equipment states (active/idle/parked)

4. MATERIALS & STOCK
   - Materials on site and their apparent condition
   - Storage organisation

5. WORKFORCE & OPERATIONS
   - Evidence of workforce presence and activities

6. SITE SAFETY & COMPLIANCE
   - Safety measures observed
   - Any concerns noted

7. SITE COVERAGE ASSESSMENT
   - How comprehensively the scan covers the site
   - Any areas that appear underrepresented

8. RECOMMENDATIONS
   - Top 3-5 actionable observations for site management

Keep the report factual and grounded in the visual evidence from the station analyses.
"""
