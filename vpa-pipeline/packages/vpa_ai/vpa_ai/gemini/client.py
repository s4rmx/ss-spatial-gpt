"""Google Gemini multimodal client."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image

from vpa_ai.config import Settings
from vpa_ai.gemini import prompts
from vpa_ai.net_dns import prefer_ipv4_dns

prefer_ipv4_dns()


def _load_image(path: Path, max_side: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / longest
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img


class GeminiClient:
    def __init__(self, settings: Settings) -> None:
        settings.require_api_key()
        self.settings = settings
        self.model_name = settings.gemini_model
        from google import genai

        self._client = genai.Client(api_key=settings.gemini_api_key)

    def _generate(self, prompt: str, images: list[Image.Image] | None = None, max_retries: int = 3) -> str:
        from google.genai import types

        parts: list[types.Part] = [types.Part.from_text(text=prompt)]
        for img in images or []:
            parts.append(types.Part.from_bytes(data=self._pil_to_jpeg_bytes(img), mime_type="image/jpeg"))

        config = types.GenerateContentConfig(system_instruction=prompts.VPA_SYSTEM_INSTRUCTION)
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=types.Content(role="user", parts=parts),
                    config=config,
                )
                text = getattr(response, "text", None) or ""
                if not text and response.candidates:
                    text = response.candidates[0].content.parts[0].text or ""
                return text.strip()
            except Exception as e:
                last_err = e
                time.sleep(2**attempt)
        raise RuntimeError(f"Gemini API failed after {max_retries} retries: {last_err}")

    @staticmethod
    def _pil_to_jpeg_bytes(img: Image.Image) -> bytes:
        import io

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _format_pair_context(self, pair_context: dict[str, Any]) -> dict[str, Any]:
        ctx = dict(pair_context)
        ctx.setdefault("pose_xy", [0.0, 0.0])
        ctx.setdefault("walk_fraction", 0.0)
        ctx.setdefault("run1_index", 0)
        ctx.setdefault("run2_index", 0)
        ctx.setdefault("run1_source_index", "n/a")
        ctx.setdefault("run2_source_index", "n/a")
        if ctx.get("run1_source_index") is None:
            ctx["run1_source_index"] = "n/a"
        if ctx.get("run2_source_index") is None:
            ctx["run2_source_index"] = "n/a"
        ctx.setdefault("match_confidence", 0.0)
        ctx.setdefault("vpr_cosim", 0.0)
        ctx.setdefault("pose_dist_units", "n/a")
        ctx.setdefault("path_distance_units", 0.0)
        ctx["scan1_label"] = self.settings.scan1_label
        ctx["scan2_label"] = self.settings.scan2_label
        return ctx

    def analyze_pair_change(
        self,
        path1: Path,
        path2: Path,
        pair_context: dict[str, Any],
    ) -> dict[str, Any]:
        ctx = self._format_pair_context(pair_context)
        prompt = prompts.PAIR_CHANGE_PROMPT.format(**ctx)
        images = [
            _load_image(path1, self.settings.image_max_side),
            _load_image(path2, self.settings.image_max_side),
        ]
        raw = self._generate(prompt, images)
        return self._parse_pair_response(raw)

    def answer_point_query(
        self,
        path1: Path,
        path2: Path,
        pair_context: dict[str, Any],
        question: str,
    ) -> str:
        ctx = self._format_pair_context(pair_context)
        ctx["question"] = question
        prompt = prompts.POINT_QUERY_PROMPT.format(**ctx)
        images = [
            _load_image(path1, self.settings.image_max_side),
            _load_image(path2, self.settings.image_max_side),
        ]
        raw = self._generate(prompt, images)
        return self._parse_query_response(raw)

    def answer_point_query_from_cache(self, vqa: dict[str, Any], question: str) -> str:
        """Text-only answer grounded on cached pair VQA (no image upload)."""
        prompt = (
            "You are a construction VPA assistant. Answer the user's question using ONLY "
            "the cached pair analysis JSON below. Be brief and concrete. If the cache does "
            "not contain enough detail, say what is known and what is missing.\n\n"
            f"USER QUESTION:\n{question.strip()}\n\n"
            f"CACHED PAIR VQA JSON:\n{json.dumps(vqa, indent=2)}\n"
        )
        return self._generate(prompt, images=None).strip()

    def synthesize_site_report(
        self,
        pair_results: list[dict],
        *,
        n_pairs: int,
        site_metadata: dict[str, Any],
        pipeline_stats: dict[str, Any],
        units_disclaimer: str,
    ) -> str:
        prompt = prompts.SITE_REPORT_SYNTHESIS_PROMPT.format(
            n_pairs=n_pairs,
            scan1_label=self.settings.scan1_label,
            scan2_label=self.settings.scan2_label,
            site_metadata_json=json.dumps(site_metadata, indent=2),
            pipeline_stats_json=json.dumps(pipeline_stats, indent=2),
            units_disclaimer=units_disclaimer,
            pair_analyses_json=json.dumps(pair_results, indent=2),
        )
        return self._generate(prompt, images=None)

    @staticmethod
    def _parse_bboxes(raw: str) -> list[dict[str, Any]]:
        m = re.search(
            r"^BBOXES:\s*\n?(.*?)(?=\n[A-Z][A-Z0-9_]*:|\Z)",
            raw,
            re.MULTILINE | re.IGNORECASE | re.DOTALL,
        )
        if not m:
            m = re.search(r"^BBOXES:\s*(.+)$", raw, re.MULTILINE | re.IGNORECASE | re.DOTALL)
        if not m:
            return []
        blob = m.group(1).strip()
        if not blob or blob.lower() in ("[]", "none", "n/a"):
            return []
        start = blob.find("[")
        end = blob.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(blob[start : end + 1])
        except json.JSONDecodeError:
            return []
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            scan = str(item.get("scan", "")).lower()
            if scan not in ("scan1", "scan2"):
                continue
            box = item.get("box")
            if not isinstance(box, list) or len(box) != 4:
                continue
            out.append(
                {
                    "label": str(item.get("label", "change")).strip() or "change",
                    "scan": scan,
                    "box": [int(x) for x in box],
                    "description": str(item.get("description", "")).strip(),
                }
            )
        return out

    @staticmethod
    def _parse_pair_response(raw: str) -> dict[str, Any]:
        def field(name: str, default: str = "") -> str:
            m = re.search(rf"^{name}:\s*(.+)$", raw, re.MULTILINE | re.IGNORECASE)
            return m.group(1).strip() if m else default

        def field_block(name: str, stop_at: str, default: str = "") -> str:
            m = re.search(
                rf"^{name}:\s*\n?(.*?)(?=\n{stop_at}:|\Z)",
                raw,
                re.MULTILINE | re.IGNORECASE | re.DOTALL,
            )
            return m.group(1).strip() if m else default

        sev_m = re.search(r"SEVERITY:\s*(\d)", raw, re.IGNORECASE)
        severity = int(sev_m.group(1)) if sev_m else 3
        cats = field("CATEGORIES", "none")
        categories = [] if cats.lower() == "none" else [c.strip() for c in cats.split(",") if c.strip()]

        if re.search(r"^MATERIALS_EQUIPMENT:", raw, re.MULTILINE | re.IGNORECASE):
            changes = field_block("CHANGES", "MATERIALS_EQUIPMENT", raw)
            materials = field_block("MATERIALS_EQUIPMENT", "ISSUES_OBSERVED", raw)
            issues = field_block("ISSUES_OBSERVED", "SEVERITY", raw)
        else:
            changes = field_block("CHANGES", "SEVERITY", raw)
            materials = ""
            issues = ""

        return {
            "changes_summary": changes,
            "materials_equipment": materials,
            "issues_observed": issues,
            "severity": max(1, min(5, severity)),
            "categories": categories,
            "location_description": field("LOCATION"),
            "ambiguity_note": field("AMBIGUITY"),
            "numeric_evidence": field_block("NUMERIC_EVIDENCE", "BBOXES", raw)
            if re.search(r"^BBOXES:", raw, re.MULTILINE | re.IGNORECASE)
            else field("NUMERIC_EVIDENCE"),
            "bboxes": GeminiClient._parse_bboxes(raw),
            "raw_text": raw,
        }

    @staticmethod
    def _parse_query_response(raw: str) -> str:
        if re.search(r"^FINDING:", raw, re.MULTILINE | re.IGNORECASE):
            return raw.strip()
        if raw.upper().startswith("ANSWER:"):
            return raw.split(":", 1)[1].strip()
        return raw.strip()
