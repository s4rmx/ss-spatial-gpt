"""Gemini: expand milestones with descriptions + checkable criteria."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import requests


def _call_gemini_json(prompt: str, *, max_output_tokens: int = 8192, timeout: float = 120.0) -> Any:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required to expand the workplan")
    model = (os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key},
                json=body,
                timeout=timeout,
            )
            if resp.status_code == 200:
                candidates = resp.json().get("candidates") or []
                if not candidates:
                    raise RuntimeError("Gemini returned no candidates")
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                return json.loads(text)
            if resp.status_code in {429, 500, 502, 503} and attempt < 3:
                time.sleep(2.0 * (2 ** attempt))
                continue
            raise RuntimeError(f"Gemini expand failed status={resp.status_code}: {resp.text[:400]}")
        except (json.JSONDecodeError, requests.RequestException) as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini expand failed: {exc}") from exc
    raise RuntimeError(f"Gemini expand failed: {last_err}")


def expand_milestones(plan: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """
    Fill description, check_criteria, expected_signals for milestones.
    By default only fills blank fields; force=True overwrites AI-owned fields (not manual_status).
    """
    milestones = list(plan.get("milestones") or [])
    if not milestones:
        return plan

    targets = []
    for m in milestones:
        needs = force or (
            not str(m.get("description") or "").strip()
            or not (m.get("check_criteria") or [])
            or not (m.get("expected_signals") or [])
        )
        if needs:
            targets.append({
                "id": m.get("id"),
                "name": m.get("name"),
                "start_date": m.get("start_date"),
                "end_date": m.get("end_date"),
            })

    if not targets:
        return plan

    prompt = (
        "You are a construction site progress auditor helping turn a schedule into "
        "visually checkable milestones from a 360° site walk / site report.\n\n"
        "For EACH milestone below, return:\n"
        "- id (unchanged)\n"
        "- description: 1–2 sentence plain expansion of what this work package means on site\n"
        "- check_criteria: 3–6 short yes/no items that could be confirmed from photos or a site narrative "
        "(no lab tests, no BIM requirements)\n"
        "- expected_signals: 3–8 keywords/phrases likely to appear in station analyses "
        "(materials, activities, equipment, objects)\n\n"
        "Return JSON only as:\n"
        '{ "milestones": [ { "id": "...", "description": "...", '
        '"check_criteria": ["..."], "expected_signals": ["..."] } ] }\n\n'
        f"Milestones:\n{json.dumps(targets, indent=2)}"
    )

    raw = _call_gemini_json(prompt)
    if isinstance(raw, list):
        updates = raw
    elif isinstance(raw, dict):
        updates = raw.get("milestones") or raw.get("items") or []
    else:
        updates = []

    by_id = {str(u.get("id")): u for u in updates if isinstance(u, dict) and u.get("id")}

    for m in milestones:
        mid = str(m.get("id") or "")
        u = by_id.get(mid)
        if not u:
            # try match by name
            name = str(m.get("name") or "").strip().lower()
            u = next(
                (x for x in updates
                 if isinstance(x, dict) and str(x.get("name") or "").strip().lower() == name),
                None,
            )
        if not u:
            continue
        if force or not str(m.get("description") or "").strip():
            m["description"] = str(u.get("description") or "").strip()
        if force or not (m.get("check_criteria") or []):
            crit = u.get("check_criteria") or []
            m["check_criteria"] = [str(c).strip() for c in crit if str(c).strip()][:8]
        if force or not (m.get("expected_signals") or []):
            sigs = u.get("expected_signals") or []
            m["expected_signals"] = [str(s).strip() for s in sigs if str(s).strip()][:10]

    plan = dict(plan)
    plan["milestones"] = milestones
    plan["expanded_at"] = datetime.now(timezone.utc).isoformat()
    return plan
