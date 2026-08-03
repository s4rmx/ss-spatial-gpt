"""Gemini function-calling tool registry for the VPA agent."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from vpa_ai.config import Settings
from vpa_ai.tools.pair_query_tool import execute_pair_query_tool
from vpa_ai.tools.schemas import ToolResult
from vpa_ai.tools.site_report_tool import execute_site_report_tool
from vpa_ai.tools.visual_evidence_tool import execute_visual_evidence_tool

ToolHandler = Callable[[Settings, dict[str, Any]], ToolResult]

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "generate_site_report",
        "description": "Generate full site visual progress report with markdown, HTML, and evidence artifacts.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "query_pair",
        "description": "Answer a targeted construction change question for one matched pair.",
        "parameters": {
            "type": "object",
            "properties": {
                "pair_id": {"type": "string", "description": "Matched pair id, e.g. m-00079"},
                "question": {"type": "string", "description": "User question about this pair"},
            },
            "required": ["pair_id", "question"],
        },
    },
    {
        "name": "get_visual_evidence",
        "description": "Return bbox/mask visual evidence payload for one pair (cache or on-demand).",
        "parameters": {
            "type": "object",
            "properties": {
                "pair_id": {"type": "string", "description": "Matched pair id, e.g. m-00079"},
            },
            "required": ["pair_id"],
        },
    },
]


def dispatch_tool(settings: Settings, name: str, args: dict[str, Any]) -> ToolResult:
    if name == "generate_site_report":
        return execute_site_report_tool(settings)
    if name == "query_pair":
        return execute_pair_query_tool(
            settings,
            pair_id=str(args.get("pair_id", "")),
            question=str(args.get("question", "")),
        )
    if name == "get_visual_evidence":
        return execute_visual_evidence_tool(settings, pair_id=str(args.get("pair_id", "")))
    return ToolResult(
        tool=name or "unknown",
        status="refused",
        message=f"Unsupported tool: {name}",
    )


def tool_result_to_json(result: ToolResult) -> str:
    return json.dumps(result.model_dump(), indent=2)
