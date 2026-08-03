"""Text-only Gemini change analysis between two site scans."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests

from workplan.assess import (
    _compact_stations,
    _report_text,
    _scan_date,
    report_is_ready,
)


def _call_gemini_json(prompt: str, *, max_output_tokens: int = 8192, timeout: float = 180.0) -> Any:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for change analysis")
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
            raise RuntimeError(f"Gemini compare failed status={resp.status_code}: {resp.text[:400]}")
        except (json.JSONDecodeError, requests.RequestException) as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini compare failed: {exc}") from exc
    raise RuntimeError(f"Gemini compare failed: {last_err}")


def _synthesis_meta(run_dir: Path) -> dict[str, Any]:
    syn_path = run_dir / "scene" / "site_synthesis.json"
    out: dict[str, Any] = {
        "n_stations": 0,
        "coverage_fraction": 0.0,
        "high_severity_count": 0,
    }
    if not syn_path.is_file():
        return out
    try:
        syn = json.loads(syn_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out
    if not isinstance(syn, dict):
        return out
    out["n_stations"] = int(syn.get("n_stations") or 0)
    try:
        out["coverage_fraction"] = float(syn.get("coverage_fraction") or 0.0)
    except (TypeError, ValueError):
        out["coverage_fraction"] = 0.0
    out["high_severity_count"] = int(syn.get("high_severity_count") or 0)
    return out


def _run_mtime(run_dir: Path) -> float:
    try:
        return run_dir.stat().st_mtime
    except OSError:
        return 0.0


def order_runs(run_dir_a: Path, run_dir_b: Path) -> tuple[Path, Path]:
    """Return (earlier, later) by scan_date, then directory mtime."""
    sa = _scan_date(run_dir_a) or ""
    sb = _scan_date(run_dir_b) or ""
    if sa and sb and sa != sb:
        return (run_dir_a, run_dir_b) if sa < sb else (run_dir_b, run_dir_a)
    if sa and not sb:
        return run_dir_a, run_dir_b
    if sb and not sa:
        return run_dir_b, run_dir_a
    # Fall back to filesystem mtime
    if _run_mtime(run_dir_a) <= _run_mtime(run_dir_b):
        return run_dir_a, run_dir_b
    return run_dir_b, run_dir_a


def _pack_run(run_dir: Path) -> dict[str, Any]:
    meta = _synthesis_meta(run_dir)
    return {
        "run_id": run_dir.name,
        "scan_date": _scan_date(run_dir),
        "n_stations": meta["n_stations"],
        "coverage_fraction": meta["coverage_fraction"],
        "high_severity_count": meta["high_severity_count"],
        "stations": _compact_stations(run_dir),
        "report_text": _report_text(run_dir, max_chars=10000),
    }


_VALID_CATEGORIES = {
    "equipment", "materials", "activities", "issues", "site_conditions", "other",
}
_VALID_DIRECTIONS = {"added", "removed", "increased", "decreased", "changed"}


def _str_list(raw: Any, *, limit: int = 12) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        s = str(x).strip()
        if s:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _normalize_key_changes(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        cat = str(item.get("category") or "other").strip().lower()
        if cat not in _VALID_CATEGORIES:
            cat = "other"
        direction = str(item.get("direction") or "changed").strip().lower()
        if direction not in _VALID_DIRECTIONS:
            direction = "changed"
        out.append({
            "category": cat,
            "title": title,
            "detail": str(item.get("detail") or "").strip(),
            "direction": direction,
        })
        if len(out) >= 30:
            break
    return out


def analyze_change(earlier_dir: Path, later_dir: Path) -> dict[str, Any]:
    if not report_is_ready(earlier_dir):
        raise ValueError(f"Site report not ready for {earlier_dir.name}")
    if not report_is_ready(later_dir):
        raise ValueError(f"Site report not ready for {later_dir.name}")

    earlier = _pack_run(earlier_dir)
    later = _pack_run(later_dir)

    prompt = (
        "You are comparing TWO construction-site 360° walk reports from the same project.\n"
        "Scan A is the EARLIER walk; Scan B is the LATER walk. Describe what changed from A → B.\n"
        "Use ONLY the text provided. Do not invent objects, counts, or events.\n"
        "If evidence is weak or absent, say so briefly rather than guessing.\n\n"
        "Return JSON with this shape:\n"
        "{\n"
        '  "summary": "2-4 sentences of overall change",\n'
        '  "severity_delta": integer (later.high_severity_count - earlier.high_severity_count),\n'
        '  "added": ["new items / activities / equipment seen in B but not A"],\n'
        '  "removed": ["items present in A that are no longer evident in B"],\n'
        '  "increased_activity": ["areas of more activity or progress in B"],\n'
        '  "key_changes": [\n'
        '    { "category": "equipment|materials|activities|issues|site_conditions|other",\n'
        '      "title": "short title",\n'
        '      "detail": "1-2 sentences",\n'
        '      "direction": "added|removed|increased|decreased|changed" }\n'
        "  ]\n"
        "}\n\n"
        f"=== SCAN A (earlier) ===\n{json.dumps({k: v for k, v in earlier.items() if k != 'stations'}, indent=2)}\n"
        f"Stations A:\n{json.dumps(earlier['stations'], indent=2)}\n\n"
        f"Report A:\n{earlier['report_text'] or '(empty)'}\n\n"
        f"=== SCAN B (later) ===\n{json.dumps({k: v for k, v in later.items() if k != 'stations'}, indent=2)}\n"
        f"Stations B:\n{json.dumps(later['stations'], indent=2)}\n\n"
        f"Report B:\n{later['report_text'] or '(empty)'}\n"
    )

    raw = _call_gemini_json(prompt)
    if not isinstance(raw, dict):
        raise RuntimeError("Gemini compare returned unexpected shape")

    try:
        severity_delta = int(raw.get("severity_delta"))
    except (TypeError, ValueError):
        severity_delta = int(later["high_severity_count"]) - int(earlier["high_severity_count"])

    return {
        "summary": str(raw.get("summary") or "").strip(),
        "severity_delta": severity_delta,
        "added": _str_list(raw.get("added")),
        "removed": _str_list(raw.get("removed")),
        "increased_activity": _str_list(raw.get("increased_activity")),
        "key_changes": _normalize_key_changes(raw.get("key_changes")),
        "earlier_high_severity": earlier["high_severity_count"],
        "later_high_severity": later["high_severity_count"],
        "earlier_n_stations": earlier["n_stations"],
        "later_n_stations": later["n_stations"],
    }


def run_compare(run_dir_a: Path, run_dir_b: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Order scans, analyze, return (meta, analysis)."""
    earlier, later = order_runs(Path(run_dir_a), Path(run_dir_b))
    if earlier.resolve() == later.resolve():
        raise ValueError("Choose two different runs to compare")
    analysis = analyze_change(earlier, later)
    meta = {
        "earlier_run_id": earlier.name,
        "later_run_id": later.name,
        "earlier_scan_date": _scan_date(earlier),
        "later_scan_date": _scan_date(later),
        "status": "done",
    }
    from compare.store import cmp_id_for

    meta["cmp_id"] = cmp_id_for(earlier.name, later.name)
    return meta, analysis
