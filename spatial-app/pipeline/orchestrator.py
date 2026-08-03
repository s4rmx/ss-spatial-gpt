"""
Pipeline orchestrator — CLI convenience wrapper around stages + counting modes.

Prefer the chat agent for interactive use. This still runs a full count path
for batch/CLI when USER_QUERY is set.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv()

from pipeline.query_parser import parse_query
from pipeline.stages import (
    RunContext,
    count_instances_edm,
    count_stock_units,
    estimate_quantity,
    presence_coverage,
)

logger = logging.getLogger(__name__)

ProgressCb = Callable[[str, int, str], None]


def run_pipeline(
    *,
    input_path: Path,
    run_dir: Path,
    user_query: str | None = None,
    progress_cb: ProgressCb | None = None,
) -> dict[str, Any]:
    """Batch detect/count path using vocab counting_mode."""
    t_start = time.time()
    run_dir.mkdir(parents=True, exist_ok=True)

    def _progress(stage: str, pct: int, msg: str) -> None:
        (run_dir / "status.json").write_text(json.dumps({
            "stage": stage, "percent": pct, "message": msg, "updated_at": time.time(),
        }) + "\n")
        if progress_cb:
            progress_cb(stage, pct, msg)
        logger.info("[%s] %d%% — %s", stage, pct, msg)

    query_text = (user_query or os.getenv("USER_QUERY", "")).strip()
    if not query_text:
        raise ValueError("USER_QUERY is required (set in .env or pass user_query=)")

    _progress("query_parse", 5, "Parsing query")
    query_result = parse_query(query_text)
    (run_dir / "query_result.json").write_text(json.dumps(query_result, indent=2) + "\n")

    label = query_result["target_label"]
    desc = query_result["description"]
    mode = query_result.get("counting_mode") or "instance_track"

    ctx = RunContext(run_dir=run_dir, input_path=Path(input_path))
    _progress("frame_extract", 15, "Extracting frames")
    frames = ctx.ensure_frames(Path(input_path))

    _progress("count", 40, f"Counting via mode={mode}")
    if mode == "instance_track":
        count_out = count_instances_edm(ctx, target_label=label, target_description=desc)
    elif mode == "stock_unit":
        count_out = count_stock_units(ctx, target_label=label, target_description=desc)
    elif mode == "vlm_estimate":
        count_out = estimate_quantity(
            ctx, target_label=label, target_description=desc, user_question=query_text
        )
    else:
        count_out = presence_coverage(ctx, target_label=label, target_description=desc)

    elapsed = time.time() - t_start
    result: dict[str, Any] = {
        "run_id": run_dir.name,
        "query": query_text,
        "query_result": query_result,
        "target_label": label,
        "target_description": desc,
        "counting_mode": mode,
        "total_frames": len(frames),
        "count": count_out,
        "instances": count_out.get("instances") if isinstance(count_out, dict) else None,
        "elapsed_seconds": round(elapsed, 2),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    _progress("done", 100, f"Complete (mode={mode})")
    return result
