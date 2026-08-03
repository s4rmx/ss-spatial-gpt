"""Gemini: assess workplan progress against a site report."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests


def _call_gemini_json(prompt: str, *, max_output_tokens: int = 8192, timeout: float = 180.0) -> Any:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required to assess workplan progress")
    model = (os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.15,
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
            raise RuntimeError(f"Gemini assess failed status={resp.status_code}: {resp.text[:400]}")
        except (json.JSONDecodeError, requests.RequestException) as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini assess failed: {exc}") from exc
    raise RuntimeError(f"Gemini assess failed: {last_err}")


def report_is_ready(run_dir: Path) -> bool:
    rs = run_dir / "report_status.json"
    html = run_dir / "report" / "site_report.html"
    if html.is_file():
        return True
    if rs.is_file():
        try:
            st = json.loads(rs.read_text(encoding="utf-8")).get("status")
            return st in ("done", "ok")
        except (OSError, json.JSONDecodeError):
            pass
    syn = run_dir / "scene" / "site_synthesis.json"
    return syn.is_file()


def _compact_stations(run_dir: Path, limit: int = 24) -> list[dict[str, Any]]:
    path = run_dir / "scene" / "frame_analyses.json"
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for row in rows[:limit]:
        if not isinstance(row, dict):
            continue
        out.append({
            "station_id": row.get("station_id"),
            "frame_name": row.get("frame_name"),
            "walk_fraction": row.get("walk_fraction"),
            "location": row.get("location"),
            "objects_present": row.get("objects_present"),
            "activities": row.get("activities"),
            "equipment": row.get("equipment"),
            "materials": row.get("materials"),
            "site_conditions": row.get("site_conditions"),
            "issues": row.get("issues"),
            "severity": row.get("severity"),
        })
    return out


def _report_text(run_dir: Path, max_chars: int = 12000) -> str:
    syn_path = run_dir / "scene" / "site_synthesis.json"
    if not syn_path.is_file():
        return ""
    try:
        syn = json.loads(syn_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    text = str(syn.get("report_text") or "").strip()
    return text[:max_chars]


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


def _normalize_criteria(raw: Any, fallback: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                crit = str(item.get("criterion") or item.get("text") or "").strip()
                verdict = str(item.get("verdict") or "unknown").strip().lower()
                if verdict not in {"met", "unmet", "unknown"}:
                    verdict = "unknown"
                if crit:
                    out.append({
                        "criterion": crit,
                        "verdict": verdict,
                        "note": str(item.get("note") or "").strip(),
                    })
            elif item:
                out.append({"criterion": str(item).strip(), "verdict": "unknown", "note": ""})
    if not out and fallback:
        out = [{"criterion": c, "verdict": "unknown", "note": ""} for c in fallback[:8]]
    return out[:10]


def assess_against_run(plan: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    milestones = list(plan.get("milestones") or [])
    if not milestones:
        raise ValueError("Workplan has no milestones")
    if not report_is_ready(run_dir):
        raise ValueError(
            "Site report not ready for this run. Generate a full site report before assessing progress."
        )

    scan_date = _scan_date(run_dir)
    stations = _compact_stations(run_dir)
    report_text = _report_text(run_dir)

    milestone_payload = []
    for m in milestones:
        milestone_payload.append({
            "id": m.get("id"),
            "name": m.get("name"),
            "start_date": m.get("start_date"),
            "end_date": m.get("end_date"),
            "description": m.get("description"),
            "check_criteria": m.get("check_criteria") or [],
            "expected_signals": m.get("expected_signals") or [],
        })

    prompt = (
        "You are assessing construction schedule progress from a single site scan "
        "(360° walk + station analyses + site synthesis report).\n\n"
        f"Scan date (as-of): {scan_date or 'unknown'}\n\n"
        "For EACH milestone, decide status and progress_pct based ONLY on evidence below. "
        "If there is no evidence the work package was observed, use status not_observed and low progress. "
        "If the package is scheduled in the future relative to scan_date and nothing is seen, "
        "not_started is fine. Use at_risk when schedule window suggests work should be underway "
        "but evidence is missing or contradictory.\n\n"
        "Also evaluate each check_criterion as met | unmet | unknown with a short note.\n"
        "Provide top-level drivers (2-4 bullets of what most supports overall %) and "
        "gaps (2-4 bullets of what was not observed or conflicts with the schedule).\n\n"
        "Allowed status: not_started | in_progress | completed | not_observed | at_risk\n"
        "progress_pct: integer 0–100\n\n"
        "Return JSON:\n"
        "{\n"
        '  "overall_pct": 0-100,\n'
        '  "summary": "1-2 sentences",\n'
        '  "drivers": ["..."],\n'
        '  "gaps": ["..."],\n'
        '  "milestones": [\n'
        '    { "id": "...", "status": "...", "progress_pct": 0, "confidence": 0.0-1.0,\n'
        '      "evidence": ["station_id or short quote"], "rationale": "...",\n'
        '      "criteria_results": [\n'
        '        { "criterion": "...", "verdict": "met|unmet|unknown", "note": "..." }\n'
        "      ] }\n"
        "  ]\n"
        "}\n\n"
        f"Milestones:\n{json.dumps(milestone_payload, indent=2)}\n\n"
        f"Station analyses:\n{json.dumps(stations, indent=2)}\n\n"
        f"Site synthesis report:\n{report_text or '(empty)'}\n"
    )

    raw = _call_gemini_json(prompt)
    if not isinstance(raw, dict):
        raise RuntimeError("Gemini assess returned unexpected shape")

    ai_rows = raw.get("milestones") or []
    by_id = {str(r.get("id")): r for r in ai_rows if isinstance(r, dict) and r.get("id")}

    assessed: list[dict[str, Any]] = []
    for m in milestones:
        mid = str(m.get("id") or "")
        ai = by_id.get(mid) or {}
        status = str(ai.get("status") or "not_observed")
        try:
            pct = int(ai.get("progress_pct"))
        except (TypeError, ValueError):
            pct = 0
        pct = max(0, min(100, pct))

        if m.get("manual_status"):
            status = str(m["manual_status"])
        if m.get("manual_progress_pct") is not None:
            try:
                pct = max(0, min(100, int(m["manual_progress_pct"])))
            except (TypeError, ValueError):
                pass

        criteria = _normalize_criteria(
            ai.get("criteria_results"),
            [str(c) for c in (m.get("check_criteria") or []) if str(c).strip()],
        )

        assessed.append({
            "id": mid,
            "name": m.get("name"),
            "status": status,
            "progress_pct": pct,
            "confidence": float(ai.get("confidence") or 0.0),
            "evidence": [str(e) for e in (ai.get("evidence") or []) if str(e).strip()][:6],
            "rationale": str(ai.get("rationale") or "").strip(),
            "criteria_results": criteria,
            "start_date": m.get("start_date"),
            "end_date": m.get("end_date"),
        })

    completed = sum(1 for a in assessed if a["status"] == "completed")
    at_risk = sum(1 for a in assessed if a["status"] == "at_risk")
    on_track = sum(1 for a in assessed if a["status"] in ("completed", "in_progress"))
    not_observed = sum(1 for a in assessed if a["status"] == "not_observed")
    try:
        overall = int(raw.get("overall_pct"))
    except (TypeError, ValueError):
        overall = int(round(sum(a["progress_pct"] for a in assessed) / max(1, len(assessed))))
    overall = max(0, min(100, overall))

    drivers = [str(x).strip() for x in (raw.get("drivers") or []) if str(x).strip()][:6]
    gaps = [str(x).strip() for x in (raw.get("gaps") or []) if str(x).strip()][:6]

    return {
        "run_id": run_dir.name,
        "scan_date": scan_date,
        "overall_pct": overall,
        "summary": str(raw.get("summary") or "").strip(),
        "drivers": drivers,
        "gaps": gaps,
        "completed_count": completed,
        "at_risk_count": at_risk,
        "on_track_count": on_track,
        "not_observed_count": not_observed,
        "milestone_count": len(assessed),
        "milestones": assessed,
    }


def persist_assessment_artifacts(run_dir: Path, assessment: dict[str, Any]) -> dict[str, Any]:
    """Write run-local assessment JSON + HTML/PDF progress report."""
    report_dir = Path(run_dir) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "progress_assessment.json"
    json_path.write_text(json.dumps(assessment, indent=2, ensure_ascii=False), encoding="utf-8")

    from report.progress_report import generate_progress_html, generate_progress_pdf

    html_path = report_dir / "progress_report.html"
    pdf_path = report_dir / "progress_report.pdf"
    generate_progress_html(assessment, html_path)
    try:
        generate_progress_pdf(assessment, pdf_path)
    except Exception as exc:  # noqa: BLE001
        # HTML is still useful if PDF deps fail
        assessment = dict(assessment)
        assessment["pdf_error"] = str(exc)
        json_path.write_text(json.dumps(assessment, indent=2, ensure_ascii=False), encoding="utf-8")
    return assessment
