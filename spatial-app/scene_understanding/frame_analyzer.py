"""
Single-image Gemini frame analyser for scene understanding.

For each sampled station, sends one 360° frame to Gemini and returns a
structured site inventory analysis with 2D bboxes.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from scene_understanding.prompts import SITE_UNDERSTANDING_SYSTEM, FRAME_ANALYSIS_PROMPT
from scene_understanding.trajectory_sampler import SampledStation

logger = logging.getLogger(__name__)


def _encode_image(path: Path, max_side: int = 1280, quality: int = 85) -> bytes:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _call_gemini(system: str, user_text: str, image_bytes: bytes, *, api_key: str, model: str, timeout: float = 90.0) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_bytes).decode()}},
                {"text": user_text},
            ],
        }],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 4096,
        },
    }
    for attempt in range(4):
        r = requests.post(url, headers={"x-goog-api-key": api_key}, json=body, timeout=timeout)
        if r.status_code == 200:
            break
        if r.status_code in {429, 500, 502, 503} and attempt < 3:
            time.sleep(2.0 * (2 ** attempt))
            continue
        raise RuntimeError(f"Gemini frame analysis failed status={r.status_code}: {r.text[:300]}")
    candidates = r.json().get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()


def _parse_field(text: str, name: str, default: str = "") -> str:
    m = re.search(rf"^{name}:\s*\n?(.*?)(?=\n[A-Z_]+:|\Z)", text, re.MULTILINE | re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else default


def _parse_bboxes(text: str) -> list[dict[str, Any]]:
    """Parse BBOXES JSON array. Must handle nested [ymin,xmin,ymax,xmax] lists."""
    m = re.search(r"BBOXES:\s*", text, re.IGNORECASE)
    if not m:
        return []
    rest = text[m.end() :].lstrip()
    # Skip a single newline after the header
    if rest.startswith("\n"):
        rest = rest[1:].lstrip()
    if not rest.startswith("["):
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(rest)
    except (json.JSONDecodeError, ValueError):
        # Fallback: balanced-bracket slice
        depth = 0
        end = -1
        for i, ch in enumerate(rest):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end < 0:
            return []
        try:
            data = json.loads(rest[:end])
        except (json.JSONDecodeError, ValueError):
            return []
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or "box" not in item:
            continue
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            box_f = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        out.append({
            "label": str(item.get("label") or "object"),
            "box": box_f,
            "description": str(item.get("description") or ""),
        })
    return out


def _parse_severity(text: str) -> int:
    m = re.search(r"SEVERITY:\s*([1-5])", text, re.IGNORECASE)
    return int(m.group(1)) if m else 1


def analyse_frame(
    station: SampledStation,
    *,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Analyse a single station frame with Gemini.

    Returns structured analysis dict including bboxes.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is required for scene analysis.")
    resolved_model = (model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")).strip()

    if not station.frame_path.exists():
        logger.warning("Frame not found: %s", station.frame_path)
        return {"station_id": station.station_id, "frame_name": station.frame_name, "error": "frame_not_found"}

    image_bytes = _encode_image(station.frame_path)
    user_prompt = FRAME_ANALYSIS_PROMPT.format(
        station_id=station.station_id,
        walk_fraction=station.walk_fraction,
        location_hint=f"XYZ≈({station.pose_xyz[0]:.1f}, {station.pose_xyz[1]:.1f}, {station.pose_xyz[2]:.1f})",
    )

    try:
        raw = _call_gemini(SITE_UNDERSTANDING_SYSTEM, user_prompt, image_bytes,
                           api_key=resolved_key, model=resolved_model)
    except Exception as exc:  # noqa: BLE001
        logger.error("Frame analysis failed for %s: %s", station.station_id, exc)
        return {
            "station_id": station.station_id,
            "frame_name": station.frame_name,
            "walk_fraction": station.walk_fraction,
            "error": str(exc),
        }

    result = {
        "station_id": station.station_id,
        "frame_name": station.frame_name,
        "frame_index": station.frame_index,
        "walk_fraction": station.walk_fraction,
        "pose_xyz": list(station.pose_xyz),
        "objects_present": _parse_field(raw, "OBJECTS_PRESENT"),
        "activities": _parse_field(raw, "ACTIVITIES"),
        "equipment": _parse_field(raw, "EQUIPMENT"),
        "materials": _parse_field(raw, "MATERIALS"),
        "site_conditions": _parse_field(raw, "SITE_CONDITIONS"),
        "issues": _parse_field(raw, "ISSUES"),
        "severity": _parse_severity(raw),
        "location": _parse_field(raw, "LOCATION"),
        "bboxes": _parse_bboxes(raw),
        "raw_text": raw,
    }

    logger.info(
        "Analysed station %s (walk=%.0f%%): severity=%d bboxes=%d",
        station.station_id, station.walk_fraction * 100,
        result["severity"], len(result["bboxes"]),
    )
    return result


def analyse_all_stations(
    stations: list[SampledStation],
    *,
    api_key: str | None = None,
    model: str | None = None,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Analyse all stations (parallel by default)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n_workers = workers or int(os.getenv("GEMINI_WORKERS", "4"))
    results: list[dict[str, Any]] = [{}] * len(stations)

    def _run(i: int, station: SampledStation) -> tuple[int, dict[str, Any]]:
        return i, analyse_frame(station, api_key=api_key, model=model)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_run, i, s): i for i, s in enumerate(stations)}
        for fut in as_completed(futs):
            i, res = fut.result()
            results[i] = res

    return results
