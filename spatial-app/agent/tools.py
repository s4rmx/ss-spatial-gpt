"""Gemini function-calling tool registry for Spatial GPT."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.logging import ProcessLogger
from pipeline.query_parser import parse_query, vocab_object_by_label, siglip_retrieval_query
from pipeline.stages import (
    RunContext,
    count_instances_edm,
    count_stock_units,
    estimate_quantity,
    locate_object,
    presence_coverage,
    retrieve_top_k,
    run_site_report,
)


@dataclass
class ToolResult:
    tool: str
    status: str  # ok | error | degraded | refused
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "parse_site_query",
        "description": "Map a natural language site question to vocab target_label, counting_mode, intent, retrieval_hard.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "User question"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "retrieve_frames",
        "description": "Retrieve top-K 360 frames most relevant to a text query via SigLIP.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "description": "Text / visual description to retrieve"},
                "target_label": {"type": "string", "description": "Optional vocab label for retrieval_hard lookup"},
                "top_k": {"type": "integer", "description": "Override RETRIEVAL_TOP_K"},
            },
            "required": ["query_text"],
        },
    },
    {
        "name": "count_instances",
        "description": "Detect and EDM-track instances for large instance_track objects (crane, truck, etc.).",
        "parameters": {
            "type": "object",
            "properties": {
                "target_label": {"type": "string"},
                "description": {"type": "string", "description": "Visual description for SigLIP + Gemini"},
            },
            "required": ["target_label", "description"],
        },
    },
    {
        "name": "count_stock_units",
        "description": "Count stock assemblies (rebar bundles, cages, meshes, staged stacks) without EDM.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_label": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["target_label", "description"],
        },
    },
    {
        "name": "presence_coverage",
        "description": "Report whether an object is present and in how many frames/stations.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_label": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["target_label", "description"],
        },
    },
    {
        "name": "estimate_quantity",
        "description": "Soft VLM quantity estimate with low confidence (not tracked IDs).",
        "parameters": {
            "type": "object",
            "properties": {
                "target_label": {"type": "string"},
                "description": {"type": "string"},
                "question": {"type": "string"},
            },
            "required": ["target_label", "description", "question"],
        },
    },
    {
        "name": "locate_object",
        "description": (
            "Find & locate an object on site: yes/no presence plus where it appears "
            "(evidence frames with Gemini detection overlays). Use for both "
            "'Is there X?' and 'Where is X?' questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_label": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["target_label", "description"],
        },
    },
    {
        "name": "generate_site_report",
        "description": "Generate full site understanding report with HTML/PDF and station evidence.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_visual_evidence",
        "description": "Return paths to overlays/evidence for an instance_id or station_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "instance_id": {"type": "string"},
                "station_id": {"type": "string"},
                "frame_name": {"type": "string"},
            },
        },
    },
]


def _ctx(run_dir: Path, plog: ProcessLogger | None = None) -> RunContext:
    return RunContext(run_dir=run_dir, plog=plog)


def _get_visual_evidence(run_dir: Path, args: dict[str, Any]) -> ToolResult:
    instance_id = str(args.get("instance_id") or "").strip()
    station_id = str(args.get("station_id") or "").strip()
    frame_name = str(args.get("frame_name") or "").strip()
    artifacts: dict[str, Any] = {}

    if instance_id:
        ev = run_dir / "evidence" / instance_id
        overlays = run_dir / "overlays_instances"
        if (ev / "annotated.jpg").exists():
            artifacts["annotated"] = str(ev / "annotated.jpg")
        if (ev / "masks").is_dir():
            artifacts["masks"] = [str(p) for p in (ev / "masks").glob("*")]
        if overlays.is_dir() and frame_name and (overlays / frame_name).exists():
            artifacts["overlay"] = str(overlays / frame_name)
        if not artifacts:
            # Fall back to instances.json best frame overlay
            inst_path = run_dir / "instances.json"
            if inst_path.exists():
                data = json.loads(inst_path.read_text())
                for inst in data.get("instances") or []:
                    if inst.get("instance_id") == instance_id:
                        best = (inst.get("best") or {}).get("frame")
                        if best and (overlays / best).exists():
                            artifacts["overlay"] = str(overlays / best)
                        break

    if station_id:
        ev = run_dir / "evidence" / station_id
        if (ev / "annotated.jpg").exists():
            artifacts["annotated"] = str(ev / "annotated.jpg")
        if (ev / "masks").is_dir():
            artifacts["masks"] = [str(p) for p in (ev / "masks").glob("*")]

    if frame_name:
        for sub in ("overlays_instances", "overlays"):
            p = run_dir / sub / frame_name
            if p.exists():
                artifacts[sub] = str(p)

    if not artifacts:
        return ToolResult(
            tool="get_visual_evidence",
            status="refused",
            message="No evidence found. Provide a valid instance_id, station_id, or frame_name after running detect/report.",
        )
    return ToolResult(
        tool="get_visual_evidence",
        status="ok",
        message="Visual evidence paths ready.",
        data=artifacts,
    )


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    *,
    run_dir: Path,
    plog: ProcessLogger | None = None,
) -> ToolResult:
    run_dir = Path(run_dir)
    logger = plog or ProcessLogger(run_dir=run_dir)
    ctx = _ctx(run_dir, logger)

    with logger.span(name, event_prefix="tool", meta={"args_keys": list(args.keys())}) as span:
        try:
            result = _dispatch_inner(name, args, ctx, run_dir)
            span["status"] = result.status
            span["meta"]["tool_status"] = result.status
            return result
        except Exception as exc:  # noqa: BLE001
            span["status"] = "error"
            span["meta"]["error"] = str(exc)
            msg = str(exc)
            if isinstance(exc, ModuleNotFoundError):
                missing = getattr(exc, "name", None) or msg
                msg = f"Missing Python package: {missing}. Install dependencies and restart the API."
            return ToolResult(tool=name or "unknown", status="error", message=msg)


def _dispatch_inner(
    name: str,
    args: dict[str, Any],
    ctx: RunContext,
    run_dir: Path,
) -> ToolResult:
    if name == "parse_site_query":
        q = str(args.get("question") or "").strip()
        if not q:
            return ToolResult(tool=name, status="refused", message="question is required")
        data = parse_query(q)
        return ToolResult(tool=name, status="ok", message=f"Mapped to {data.get('target_label')}", data=data)

    if name == "retrieve_frames":
        query_text = str(args.get("query_text") or "").strip()
        label = str(args.get("target_label") or "").strip()
        if not query_text and not label:
            return ToolResult(tool=name, status="refused", message="query_text or target_label is required")
        hard = False
        if label:
            obj = vocab_object_by_label(label)
            hard = bool(obj and obj.get("retrieval_hard"))
            # Prefer short SigLIP query from vocab/label; free-form query_text only if no label
            query_text = siglip_retrieval_query(label, description=query_text or None)
        top_k = args.get("top_k")
        data = retrieve_top_k(
            ctx, query_text,
            top_k=int(top_k) if top_k is not None else None,
            retrieval_hard=hard,
        )
        return ToolResult(
            tool=name,
            status=str(data.get("status") or "ok"),
            message=str(data.get("message") or ""),
            data=data,
        )

    if name == "count_instances":
        label = str(args.get("target_label") or "").strip()
        desc = str(args.get("description") or "").strip()
        obj = vocab_object_by_label(label) or {}
        mode = obj.get("counting_mode") or "instance_track"
        if mode != "instance_track":
            return ToolResult(
                tool=name,
                status="refused",
                message=f"{label} has counting_mode={mode}. Use count_stock_units, presence_coverage, or estimate_quantity instead.",
                data={"counting_mode": mode, "target_label": label},
            )
        data = count_instances_edm(ctx, target_label=label, target_description=desc or obj.get("description", ""))
        return ToolResult(tool=name, status="ok", message=f"Tracked {data.get('n_instances', 0)} instances", data=data)

    if name == "count_stock_units":
        label = str(args.get("target_label") or "").strip()
        desc = str(args.get("description") or "").strip()
        data = count_stock_units(ctx, target_label=label, target_description=desc)
        return ToolResult(tool=name, status=str(data.get("status") or "ok"), message=str(data.get("message") or ""), data=data)

    if name == "presence_coverage":
        label = str(args.get("target_label") or "").strip()
        desc = str(args.get("description") or "").strip()
        data = presence_coverage(ctx, target_label=label, target_description=desc)
        return ToolResult(tool=name, status="ok", message=str(data.get("message") or ""), data=data)

    if name == "estimate_quantity":
        label = str(args.get("target_label") or "").strip()
        desc = str(args.get("description") or "").strip()
        question = str(args.get("question") or f"How many {label}?").strip()
        data = estimate_quantity(ctx, target_label=label, target_description=desc, user_question=question)
        return ToolResult(tool=name, status=str(data.get("status") or "ok"), message=str(data.get("note") or data.get("disclaimer") or ""), data=data)

    # answer_presence is a legacy alias — same pipeline as locate_object
    if name in {"locate_object", "answer_presence"}:
        label = str(args.get("target_label") or "").strip()
        desc = str(args.get("description") or "").strip()
        data = locate_object(ctx, target_label=label, target_description=desc)
        return ToolResult(
            tool="locate_object",
            status=str(data.get("status") or "ok"),
            message=str(data.get("message") or data.get("location_text") or ""),
            data=data,
        )

    if name == "generate_site_report":
        data = run_site_report(ctx)
        return ToolResult(tool=name, status="ok", message="Site report generated.", data=data)

    if name == "get_visual_evidence":
        return _get_visual_evidence(run_dir, args)

    return ToolResult(tool=name or "unknown", status="refused", message=f"Unsupported tool: {name}")


def tool_result_to_json(result: ToolResult) -> str:
    return json.dumps(
        {"tool": result.tool, "status": result.status, "message": result.message, "data": result.data},
        indent=2,
        default=str,
    )
