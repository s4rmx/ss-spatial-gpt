"""
Phase 2 — Gemini single-class object detector.

Sends one image to Gemini and returns bbox detections for the target object
class only, using the vocabulary description to ground the prompt.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import requests
from PIL import Image

from pipeline.geometry import box_area_fraction, norm1000_to_xyxy

logger = logging.getLogger(__name__)


GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "instances": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "category": {"type": "STRING"},
                    "bbox_2d": {
                        "type": "ARRAY",
                        "items": {"type": "NUMBER"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["category", "bbox_2d", "confidence"],
            },
        }
    },
    "required": ["instances"],
}


@dataclass(frozen=True)
class DetectedInstance:
    category: str
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class DetectionResult:
    instances: list[DetectedInstance]
    model: str
    latency_seconds: float
    original_size: tuple[int, int]
    sent_size: tuple[int, int]
    frame_name: str


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _encode_image(image: Image.Image) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    rgb = image.convert("RGB")
    original = rgb.size
    max_side = max(64, _env_int("GEMINI_MAX_IMAGE_SIDE", 1280))
    quality = min(95, max(40, _env_int("GEMINI_JPEG_QUALITY", 85)))
    w, h = original
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), original, rgb.size


def _strip_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _repair_json(text: str) -> str:
    return re.sub(r",(\s*[\]}])", r"\1", text)


def _loads_lenient(text: str) -> Any:
    cleaned = _strip_fences(text)
    for cand in [cleaned, _repair_json(cleaned)]:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned.lstrip())
        return obj
    except json.JSONDecodeError:
        pass
    objs = []
    for m in re.finditer(r"\{[^{}]*?\"bbox_2d\"[^{}]*?\}", text, re.DOTALL):
        try:
            objs.append(json.loads(_repair_json(m.group(0))))
        except json.JSONDecodeError:
            continue
    if objs:
        return {"instances": objs}
    raise json.JSONDecodeError("unable to parse", cleaned, 0)


def _extract_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "\n".join(p["text"] for p in parts if isinstance(p, dict) and "text" in p).strip()


def detect_objects(
    image: Image.Image,
    *,
    target_label: str,
    target_description: str,
    api_key: str | None = None,
    model: str | None = None,
    frame_name: str = "frame",
    min_confidence: float = 0.3,
    min_area_fraction: float = 0.001,
) -> DetectionResult:
    """
    Detect instances of target_label in image using Gemini.

    target_description: the vocab description string (visual grounding).
    Returns DetectionResult with pixel-space xyxy bboxes.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    resolved_model = (model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")).strip()
    timeout = _env_float("GEMINI_TIMEOUT_SECONDS", 90.0)
    max_retries = max(1, _env_int("GEMINI_MAX_RETRIES", 5))
    retry_base = max(0.5, _env_float("GEMINI_RETRY_BASE_SECONDS", 2.0))
    temperature = _env_float("GEMINI_TEMPERATURE", 0.5)
    max_out = max(256, _env_int("GEMINI_MAX_OUTPUT_TOKENS", 8192))

    jpeg_bytes, original_size, sent_size = _encode_image(image)
    full_w, full_h = original_size

    system_prompt = (
        f"You are a precise object detector for construction site 360° panoramas.\n\n"
        f"Your job: find EVERY distinct visible instance of '{target_label}' in the image.\n\n"
        f"Object description: {target_description}\n\n"
        f"Rules:\n"
        f"- Only detect objects that match this description. Do not detect other objects.\n"
        f"- Prefer precision over recall. Empty results are fine.\n"
        f"- One bounding box per physical instance.\n"
        f"- Cap at 20 instances. Keep JSON compact.\n"
        f"- Coordinates use a 0–1000 normalized grid: bbox_2d = [ymin, xmin, ymax, xmax].\n"
        f"- Respond with a single JSON object only. No markdown, no commentary."
    )
    user_text = (
        f"Detect all instances of: {target_label}\n"
        f"Description: {target_description}\n\n"
        f'Return ONLY: {{"instances":[{{"category":"{target_label}","bbox_2d":[ymin,xmin,ymax,xmax],"confidence":0.0}}]}}\n'
        f"Use only the allowed category key: {target_label}. If none visible: {{\"instances\": []}}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{resolved_model}:generateContent"
    headers = {"x-goog-api-key": resolved_key}

    def _body(*, with_schema: bool = True) -> dict[str, Any]:
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg_bytes).decode()}},
                    {"text": user_text},
                ],
            }],
            "generationConfig": {
                "temperature": temperature,
                "topP": 0.9,
                "maxOutputTokens": max_out,
                "responseMimeType": "application/json",
            },
        }
        if with_schema:
            body["generationConfig"]["responseSchema"] = GEMINI_RESPONSE_SCHEMA
        return body

    started = time.time()
    resp = None
    use_schema = True
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(url, headers=headers, json=_body(with_schema=use_schema), timeout=timeout)
            latency = time.time() - started
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            if attempt < max_retries:
                time.sleep(retry_base * (2 ** (attempt - 1)))
                continue
            raise RuntimeError(f"Gemini detect network failure: {exc}") from exc

        if r.status_code == 200:
            resp = r
            break
        if use_schema and r.status_code == 400 and "responseSchema" in r.text.lower():
            use_schema = False
            continue
        if r.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
            time.sleep(retry_base * (2 ** (attempt - 1)))
            continue
        raise RuntimeError(f"Gemini detect failed status={r.status_code}: {r.text[:400]}")

    if resp is None:
        return DetectionResult([], resolved_model, time.time() - started, original_size, sent_size, frame_name)

    latency = time.time() - started
    raw_text = _strip_fences(_extract_text(resp.json()))

    if not raw_text:
        return DetectionResult([], resolved_model, latency, original_size, sent_size, frame_name)

    try:
        parsed = _loads_lenient(raw_text)
    except json.JSONDecodeError:
        return DetectionResult([], resolved_model, latency, original_size, sent_size, frame_name)

    raw_list = parsed if isinstance(parsed, list) else (parsed.get("instances") or [])
    instances: list[DetectedInstance] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            xyxy = norm1000_to_xyxy(bbox, width=full_w, height=full_h)
        except Exception:  # noqa: BLE001
            continue
        conf = float(item.get("confidence") or 0.0)
        if conf < min_confidence:
            continue
        if box_area_fraction(xyxy, full_w, full_h) < min_area_fraction:
            continue
        instances.append(DetectedInstance(
            category=target_label,
            bbox_xyxy=xyxy,
            confidence=conf,
            raw=item,
        ))

    logger.info(
        "Gemini detect %s: kept=%d latency=%.2fs model=%s",
        frame_name, len(instances), latency, resolved_model,
    )
    return DetectionResult(instances, resolved_model, latency, original_size, sent_size, frame_name)
