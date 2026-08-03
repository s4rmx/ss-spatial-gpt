"""
Site synthesiser — Gemini text-only call that produces the final site report
by aggregating all per-station analyses into a comprehensive document.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

from scene_understanding.prompts import SITE_SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)


def synthesise_site_report(
    station_analyses: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    site_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate a comprehensive site report from all station analyses.

    Returns:
        {
            "report_text": "...",       # Full markdown report
            "n_stations": int,
            "coverage_fraction": float, # max walk_fraction − min walk_fraction
            "high_severity_count": int,
        }
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is required for site synthesis.")
    resolved_model = (model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")).strip()

    valid_analyses = [a for a in station_analyses if not a.get("error")]
    if not valid_analyses:
        return {
            "report_text": "Insufficient station data for site report.",
            "n_stations": 0,
            "coverage_fraction": 0.0,
            "high_severity_count": 0,
        }

    walk_fractions = [a.get("walk_fraction", 0.0) for a in valid_analyses]
    coverage = max(walk_fractions) - min(walk_fractions) if len(walk_fractions) > 1 else 0.0
    high_sev = sum(1 for a in valid_analyses if a.get("severity", 1) >= 4)

    # Trim raw_text from station analyses for token efficiency
    compact_analyses = []
    for a in valid_analyses:
        compact_analyses.append({
            "station_id": a.get("station_id"),
            "walk_fraction": a.get("walk_fraction"),
            "objects_present": a.get("objects_present"),
            "activities": a.get("activities"),
            "equipment": a.get("equipment"),
            "materials": a.get("materials"),
            "site_conditions": a.get("site_conditions"),
            "issues": a.get("issues"),
            "severity": a.get("severity"),
            "location": a.get("location"),
        })

    prompt = SITE_SYNTHESIS_PROMPT.format(
        n_stations=len(valid_analyses),
        site_metadata_json=json.dumps(site_metadata or {}, indent=2),
        station_analyses_json=json.dumps(compact_analyses, indent=2),
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{resolved_model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 8192},
    }

    for attempt in range(4):
        r = requests.post(url, headers={"x-goog-api-key": resolved_key}, json=body, timeout=120)
        if r.status_code == 200:
            break
        if r.status_code in {429, 500, 502, 503} and attempt < 3:
            time.sleep(2.0 * (2 ** attempt))
            continue
        raise RuntimeError(f"Site synthesis Gemini call failed status={r.status_code}: {r.text[:300]}")

    candidates = r.json().get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
    report_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

    return {
        "report_text": report_text,
        "n_stations": len(valid_analyses),
        "coverage_fraction": round(coverage, 3),
        "high_severity_count": high_sev,
    }
