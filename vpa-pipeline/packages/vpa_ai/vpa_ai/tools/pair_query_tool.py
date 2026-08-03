"""Tool 2: targeted pair query."""

from __future__ import annotations

from vpa_ai.config import Settings
from vpa_ai.flows.point_query import run_point_query
from vpa_ai.tools.schemas import PairQueryToolResult, ToolResult


def execute_pair_query_tool(settings: Settings, *, pair_id: str, question: str) -> ToolResult:
    pair_id = (pair_id or "").strip()
    question = (question or "").strip()
    if not pair_id:
        return ToolResult(
            tool="query_pair",
            status="refused",
            message="pair_id is required for pair-specific queries.",
        )
    if not question:
        return ToolResult(
            tool="query_pair",
            status="refused",
            message="question is required for pair-specific queries.",
        )
    try:
        record, timings = run_point_query(settings, question=question, pair_id=pair_id)
        payload = PairQueryToolResult(
            query_id=record.query_id,
            pair_id=record.pair_id,
            question=record.question,
            answer=record.answer,
        )
        data = payload.to_tool_dict()
        data["_timings"] = timings
        return ToolResult(
            tool="query_pair",
            status="ok",
            message=f"Answered query for {record.pair_id}.",
            data=data,
        )
    except KeyError:
        return ToolResult(
            tool="query_pair",
            status="error",
            message=f"pair_id not found: {pair_id}. Use list-pairs to see valid IDs.",
        )
    except Exception as exc:
        return ToolResult(
            tool="query_pair",
            status="error",
            message=str(exc),
        )
