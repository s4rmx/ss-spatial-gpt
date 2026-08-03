"""
Phase 0 — Query Understanding.

A single Gemini call cross-references the user's natural language query
against construction_site_object_vocabulary.json and returns the canonical
target label, counting_mode, intent, and visual description.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

_VOCAB_PATH = Path(__file__).resolve().parents[1] / "construction_site_object_vocabulary.json"

_VALID_INTENTS = {"count", "locate", "presence", "show", "report", "evidence", "other"}
_VALID_MODES = {"instance_track", "stock_unit", "presence", "vlm_estimate"}


def load_vocabulary(vocab_path: Path | None = None) -> dict[str, Any]:
    path = vocab_path or _VOCAB_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def vocab_object_by_label(label: str, vocab: dict[str, Any] | None = None) -> dict[str, Any] | None:
    vocab = vocab or load_vocabulary()
    for obj in vocab.get("objects") or []:
        if obj.get("label") == label:
            return obj
    return None


def siglip_retrieval_query(
    label: str,
    *,
    description: str | None = None,
    vocab: dict[str, Any] | None = None,
) -> str:
    """
    Short text for SigLIP — no LLM.

    Prefer vocab ``retrieval_query`` if set; else ``label`` with underscores → spaces.
    Long ``description`` is for detection prompts only and is intentionally ignored here.
    """
    _ = description  # kept for call-site clarity; not used for SigLIP
    label = (label or "").strip()
    obj = vocab_object_by_label(label, vocab) if label else None
    if obj:
        custom = str(obj.get("retrieval_query") or "").strip()
        if custom:
            return custom
        lab = str(obj.get("label") or label)
        return lab.replace("_", " ").strip()
    if label:
        return label.replace("_", " ").strip()
    return ""


def _infer_intent(user_query: str) -> str:
    q = user_query.lower().strip()
    if re.search(r"\b(report|site overview|what's on site|what is on site|summarize site)\b", q):
        return "report"
    if re.search(r"\b(where|location|locate)\b", q):
        return "locate"
    if re.search(r"\b(is there|are there|any .+ on site|present)\b", q):
        return "presence"
    if re.search(r"\b(show|see|look at|find me|gallery)\b", q):
        return "show"
    if re.search(r"\b(evidence|mask|overlay|bbox)\b", q):
        return "evidence"
    if re.search(r"\b(how many|count|number of)\b", q):
        return "count"
    return "other"


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _infer_label_from_query(
    user_query: str,
    objects: list[dict[str, Any]],
    label_aliases: dict[str, str],
) -> tuple[str, list[str], str]:
    known_labels = sorted(str(obj.get("label") or "").strip() for obj in objects if obj.get("label"))
    if not known_labels:
        raise RuntimeError("Vocabulary is empty; cannot recover query parse fallback.")

    query_lower = user_query.lower()

    # 1) Alias match first (deterministic: longest alias, then alias text).
    alias_hits: list[tuple[int, str, str]] = []
    for alias_raw, canonical_raw in (label_aliases or {}).items():
        alias = str(alias_raw or "").strip().lower()
        canonical = str(canonical_raw or "").strip()
        if not alias or canonical not in known_labels:
            continue
        alias_pattern = r"\b" + re.escape(alias).replace(r"\ ", r"\s+") + r"\b"
        if re.search(alias_pattern, query_lower):
            alias_hits.append((-len(alias), alias, canonical))
    if alias_hits:
        alias_hits.sort()
        best = alias_hits[0]
        return best[2], [best[1]], "fallback via alias match"

    # 2) Exact label words in query.
    label_word_hits: list[tuple[int, str]] = []
    for label in known_labels:
        label_words = label.replace("_", " ").lower()
        label_pattern = r"\b" + re.escape(label_words).replace(r"\ ", r"\s+") + r"\b"
        if re.search(label_pattern, query_lower):
            label_word_hits.append((-len(label_words), label))
    if label_word_hits:
        label_word_hits.sort()
        return label_word_hits[0][1], [], "fallback via exact label words"

    # 3) Token overlap scoring.
    query_tokens = _tokenize(user_query)
    scored: list[tuple[int, str]] = []
    for label in known_labels:
        label_tokens = _tokenize(label.replace("_", " "))
        overlap = len(query_tokens & label_tokens)
        scored.append((overlap, label))
    scored.sort(key=lambda x: (-x[0], x[1]))
    best_overlap, best_label = scored[0]
    if best_overlap > 0:
        return best_label, [], "fallback via token overlap"
    return best_label, [], "fallback via deterministic default"


def _call_gemini_text(prompt: str, api_key: str, model: str, timeout: float = 60.0) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(4):
        resp = requests.post(url, headers={"x-goog-api-key": api_key}, json=body, timeout=timeout)
        if resp.status_code == 200:
            break
        if resp.status_code in {429, 500, 502, 503} and attempt < 3:
            time.sleep(2.0 * (2 ** attempt))
            continue
        raise RuntimeError(f"Gemini query-parse failed status={resp.status_code}: {resp.text[:400]}")
    candidates = resp.json().get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates for query parsing")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    return text


def parse_query(
    user_query: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    vocab_path: Path | None = None,
) -> dict[str, Any]:
    """
    Parse the user's natural language query against the vocabulary.

    Returns target_label, description, counting_mode, intent, retrieval_hard, etc.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is required for query parsing.")
    resolved_model = (model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")).strip()

    vocab = load_vocabulary(vocab_path)
    objects = vocab.get("objects") or []
    label_aliases = vocab.get("label_aliases") or {}

    vocab_summary = "\n".join(
        f'  - "{obj["label"]}" [{obj.get("counting_mode", "instance_track")}]: {obj["description"][:120]}'
        for obj in objects
    )
    aliases_summary = json.dumps(label_aliases, indent=2)

    prompt = f"""You are a construction site AI assistant. A user has submitted a query about a construction site.
Identify which single vocabulary object best matches what the user wants, and classify their intent.

USER QUERY: "{user_query}"

VOCABULARY OBJECTS (label [counting_mode]: description):
{vocab_summary}

LABEL ALIASES (free-form → canonical):
{aliases_summary}

Instructions:
1. Match the user's query to the single most relevant vocabulary label.
2. Consider aliases when matching. Prefer stock_unit labels (rebar_bundle/cage/mesh) over inventing individual bars.
3. If no object clearly matches, choose the closest one and mark confidence as "low".
4. Set intent to one of: count, locate, presence, show, report, evidence, other
5. Return ONLY a JSON object with these fields:
   - "target_label": exact canonical label from the vocabulary
   - "description": full description string for that label from the vocabulary
   - "intent": count|locate|presence|show|report|evidence|other
   - "confidence": "high", "medium", or "low"
   - "aliases_matched": list of alias strings that matched (empty list if none)
   - "reasoning": 1-2 sentence explanation
"""

    raw = _call_gemini_text(prompt, resolved_key, resolved_model)

    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()

    def _recover_field(raw_text: str, field_name: str) -> str:
        m = re.search(rf'"{re.escape(field_name)}"\s*:\s*"([^"]+)"', raw_text or "", flags=re.IGNORECASE)
        return (m.group(1).strip() if m else "")

    fallback_reason = ""
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        recovered_label = _recover_field(raw, "target_label")
        recovered_intent = _recover_field(raw, "intent").lower()
        label, aliases_matched, infer_reason = _infer_label_from_query(user_query, objects, label_aliases)
        if recovered_label:
            known_labels = {obj["label"] for obj in objects}
            normalized = recovered_label.lower().replace(" ", "_").replace("-", "_")
            canonical = label_aliases.get(normalized, recovered_label)
            if canonical in known_labels:
                label = canonical
                infer_reason = "fallback via regex-recovered label"
                aliases_matched = ([recovered_label] if canonical != recovered_label else [])
        obj = vocab_object_by_label(label, vocab) or {}
        intent = recovered_intent if recovered_intent in _VALID_INTENTS else _infer_intent(user_query)
        result = {
            "target_label": label,
            "description": obj.get("description", ""),
            "intent": intent,
            "confidence": "low",
            "aliases_matched": aliases_matched,
            "reasoning": f"Used local fallback because model JSON was invalid/truncated; {infer_reason}.",
        }
        fallback_reason = "json_decode_fallback"

    label = str(result.get("target_label") or "").strip()

    known_labels = {obj["label"] for obj in objects}
    if not label or label not in known_labels:
        canonical = label_aliases.get(label.lower().replace(" ", "_").replace("-", "_"))
        if canonical and canonical in known_labels:
            result["target_label"] = canonical
            label = canonical
        else:
            inferred_label, aliases_matched, infer_reason = _infer_label_from_query(user_query, objects, label_aliases)
            result["target_label"] = inferred_label
            label = inferred_label
            if not result.get("aliases_matched"):
                result["aliases_matched"] = aliases_matched
            fallback_prefix = "Used local fallback because returned label was missing/invalid"
            current_reasoning = str(result.get("reasoning") or "").strip()
            result["reasoning"] = (
                f"{current_reasoning} " if current_reasoning else ""
            ) + f"{fallback_prefix}; {infer_reason}."
            result["confidence"] = "low"
            fallback_reason = fallback_reason or "invalid_label_fallback"

    obj = vocab_object_by_label(label, vocab) or {}
    # Always source description from vocabulary.
    result["description"] = obj.get("description", "")

    # Authoritative mode/hard flags from vocab (not model)
    mode = str(obj.get("counting_mode") or "instance_track")
    if mode not in _VALID_MODES:
        mode = "instance_track"
    result["counting_mode"] = mode
    result["retrieval_hard"] = bool(obj.get("retrieval_hard", False))
    result["retrieval_query"] = siglip_retrieval_query(label, vocab=vocab)

    intent = str(result.get("intent") or "").strip().lower()
    if intent not in _VALID_INTENTS:
        intent = _infer_intent(user_query)
    result["intent"] = intent
    result["query"] = user_query

    logger.info(
        "Query parsed: label=%r mode=%s intent=%s hard=%s confidence=%s fallback=%s",
        result.get("target_label"),
        result.get("counting_mode"),
        result.get("intent"),
        result.get("retrieval_hard"),
        result.get("confidence"),
        fallback_reason or "none",
    )
    return result
