"""Flow 2: targeted point query on a single matched pair."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from vpa_ai.config import Settings
from vpa_ai.gemini.client import GeminiClient
from vpa_ai.io.enrich_trajectory import enrich_pairs
from vpa_ai.io.load_matching import load_aligned_pairs, load_bundle
from vpa_ai.io.report_context import pair_context_dict
from vpa_ai.io.storage import append_jsonl, ensure_ai_dirs, write_model
from vpa_ai.models.matched_pair import MatchedPairWithTrajectory
from vpa_ai.models.query_record import QueryRecord
from vpa_ai.models.ticket import Ticket
from vpa_ai.net_dns import is_dns_error


def _load_enriched(settings: Settings) -> tuple[dict, list[MatchedPairWithTrajectory]]:
    enriched_path = settings.output_root / "step3_aligned_pairs_enriched.json"
    if enriched_path.exists():
        data = json.loads(enriched_path.read_text(encoding="utf-8"))
        return load_bundle(settings), [MatchedPairWithTrajectory.model_validate(d) for d in data]
    bundle = load_bundle(settings)
    raw = load_aligned_pairs(settings)
    return bundle, enrich_pairs(raw, bundle, settings.conf_pair_min)


def find_pair(
    enriched: list[MatchedPairWithTrajectory],
    pair_id: str | None = None,
    run1_index: int | None = None,
) -> MatchedPairWithTrajectory:
    if pair_id:
        for p in enriched:
            if p.pair_id == pair_id:
                return p
        raise KeyError(f"pair_id not found: {pair_id}")
    if run1_index is not None:
        for p in enriched:
            if p.run1_index == run1_index:
                return p
        raise KeyError(f"run1_index not found in confident pairs: {run1_index}")
    raise ValueError("Provide --pair-id or --run1-index")


def _cached_vqa_path(settings: Settings, pair_id: str) -> Path:
    return settings.ai_dir() / "pair_vqa" / f"{pair_id}.json"


def _format_cached_vqa_answer(vqa: dict, question: str) -> str:
    """Fast offline answer from site-report pair VQA (no Gemini / no image upload)."""
    lines = [
        f"Pair {vqa.get('pair_id', '?')} (from cached site-report VQA):",
        "",
        "Changes:",
        str(vqa.get("changes_summary") or "(none recorded)"),
        "",
        "Materials / equipment:",
        str(vqa.get("materials_equipment") or "(none recorded)"),
        "",
        "Issues:",
        str(vqa.get("issues_observed") or "(none recorded)"),
    ]
    sev = vqa.get("severity")
    cats = vqa.get("categories") or []
    if sev is not None:
        lines.extend(["", f"Severity: {sev}"])
    if cats:
        lines.append(f"Categories: {', '.join(str(c) for c in cats)}")
    loc = vqa.get("location_description")
    if loc:
        lines.extend(["", f"Location: {loc}"])
    if question.strip():
        lines.extend(["", f"(Question was: {question.strip()})"])
    return "\n".join(lines)


def run_point_query(
    settings: Settings,
    question: str,
    pair_id: str | None = None,
    run1_index: int | None = None,
) -> tuple[QueryRecord, list[dict[str, Any]]]:
    settings.require_api_key()
    timings: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    bundle, enriched = _load_enriched(settings)
    pair = find_pair(enriched, pair_id=pair_id, run1_index=run1_index)
    p1, p2 = pair.image_paths(bundle)
    timings.append(
        {
            "step": "load_context",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "status": "ok",
        }
    )

    cache_path = _cached_vqa_path(settings, pair.pair_id)
    model_used = settings.gemini_model

    # Docker latency win: reuse site-report VQA instead of re-uploading two 1024px images.
    t1 = time.perf_counter()
    answer_mode = "multimodal"
    if cache_path.exists():
        vqa = json.loads(cache_path.read_text(encoding="utf-8"))
        client = GeminiClient(settings)
        try:
            answer = client.answer_point_query_from_cache(vqa, question)
            answer_mode = "cache_gemini"
            cache_status = "ok"
        except Exception as exc:
            # Always keep chat usable under Docker DNS flakes.
            answer = _format_cached_vqa_answer(vqa, question)
            tag = "offline-cache" if is_dns_error(exc) else f"cache-fallback({type(exc).__name__})"
            model_used = f"{vqa.get('model', 'cached')}+{tag}"
            answer_mode = "cache_offline"
            cache_status = "fallback"
    else:
        client = GeminiClient(settings)
        answer = client.answer_point_query(
            Path(p1), Path(p2), pair_context_dict(pair), question
        )
        cache_status = "ok"
    timings.append(
        {
            "step": "cache_or_gemini",
            "duration_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            "status": cache_status,
            "detail": answer_mode,
        }
    )

    record = QueryRecord(
        query_id=str(uuid.uuid4()),
        pair_id=pair.pair_id,
        run1_index=pair.run1_index,
        question=question,
        answer=answer,
        pose_xy=pair.pose_xy,
        walk_fraction=pair.walk_fraction,
        model=model_used,
    )
    t2 = time.perf_counter()
    ai = ensure_ai_dirs(settings.output_root)
    append_jsonl(ai / "queries" / "query_log.jsonl", record.model_dump())
    write_model(ai / "queries" / f"{record.query_id}.json", record)
    timings.append(
        {
            "step": "persist_query",
            "duration_ms": round((time.perf_counter() - t2) * 1000.0, 3),
            "status": "ok",
        }
    )
    return record, timings


def create_ticket_from_query(
    settings: Settings,
    query_id: str,
    severity: int = 3,
) -> Ticket:
    from vpa_ai.io.storage import read_jsonl

    ai = ensure_ai_dirs(settings.output_root)

    query_path = ai / "queries" / f"{query_id}.json"
    if query_path.exists():
        record = QueryRecord.model_validate(json.loads(query_path.read_text(encoding="utf-8")))
    else:
        rows = read_jsonl(ai / "queries" / "query_log.jsonl")
        row = next((r for r in rows if r.get("query_id") == query_id), None)
        if row is None:
            raise FileNotFoundError(f"Query not found: {query_id}")
        record = QueryRecord.model_validate(row)

    ticket = Ticket(
        ticket_id=str(uuid.uuid4()),
        query_id=record.query_id,
        pair_id=record.pair_id,
        question=record.question,
        answer=record.answer,
        pose_xy=record.pose_xy,
        walk_fraction=record.walk_fraction,
        severity=severity,
    )
    write_model(ai / "tickets" / f"{ticket.ticket_id}.json", ticket)
    return ticket
