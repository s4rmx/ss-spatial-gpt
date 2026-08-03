"""Gemini tool-calling orchestrator for Spatial GPT chat."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.logging import get_logger
from agent.system_prompt import SITE_AGENT_SYSTEM_INSTRUCTION
from agent.tools import TOOL_SCHEMAS, ToolResult, dispatch_tool, tool_result_to_json


def _format_tool_failure(name: str, result: ToolResult) -> str:
    """User-facing message when a tool errors or refuses — never leave a half-parse reply."""
    raw = (result.message or "").strip()
    lower = raw.lower()
    if "open_clip" in lower or "no module named 'open_clip'" in lower:
        return (
            "I couldn't search the scan frames because the vision retrieval package "
            "(`open_clip`) is not installed in this server environment.\n\n"
            "Fix: `pip install open_clip_torch` (or `pip install -r requirements.txt`), "
            "restart the API, then ask again."
        )
    if result.status == "refused":
        return raw or f"I can't do that with `{name}`."
    detail = raw or "unknown error"
    return (
        f"That analysis failed while running `{name}`.\n\n"
        f"Error: {detail}\n\n"
        "You can retry the question, or check the Logs tab for details."
    )


@dataclass
class AgentTurnResult:
    session_id: str
    user_message: str
    assistant_message: str
    tool_used: str | None = None
    tool_status: str | None = None
    tool_data: dict[str, Any] = field(default_factory=dict)
    refused: bool = False
    timings: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0


class SiteAgentOrchestrator:
    """Routes NL requests to approved Spatial GPT tools via Gemini function calling."""

    def __init__(self, run_dir: Path, *, session_id: str = "") -> None:
        self.run_dir = Path(run_dir)
        self.session_id = session_id
        self.plog = get_logger(self.run_dir, session_id=session_id)
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for the chat agent.")
        self.model = (
            os.getenv("AGENT_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash"
        ).strip()
        self.max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))

        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._history: list[Any] = []
        self._declarations = [
            types.FunctionDeclaration(
                name=schema["name"],
                description=schema["description"],
                parameters=schema["parameters"],
            )
            for schema in TOOL_SCHEMAS
        ]
        self._tools = [types.Tool(function_declarations=self._declarations)]
        self._hydrate_history_from_disk()

    def _hydrate_history_from_disk(self) -> None:
        """Rebuild Gemini chat contents from persisted session turns after restart/refresh."""
        if not self.session_id:
            return
        try:
            from agent.session import load_session_turns
            turns = load_session_turns(self.run_dir, self.session_id)
        except Exception:  # noqa: BLE001
            return
        if not turns:
            return
        types = self._types
        contents: list[Any] = []
        for turn in turns:
            user = str(turn.get("user_message") or "").strip()
            assistant = str(turn.get("assistant_message") or "").strip()
            if user and user.lower() not in {"/reset", "reset"}:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user)]))
            if assistant:
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=assistant)]))
        self._history = contents[-20:]

    def _generate(self, contents: list[Any], *, with_tools: bool = True) -> Any:
        types = self._types
        config_kw: dict[str, Any] = {
            "system_instruction": SITE_AGENT_SYSTEM_INSTRUCTION,
            "temperature": 0.2,
        }
        if with_tools:
            config_kw["tools"] = self._tools
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                return self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kw),
                )
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
                continue
        raise RuntimeError(f"Gemini agent call failed: {last_err}")

    def run_turn(self, user_message: str, session_id: str | None = None) -> AgentTurnResult:
        sid = session_id or self.session_id or "default"
        self.session_id = sid
        self.plog.session_id = sid
        turn_t0 = time.perf_counter()
        timings: list[dict[str, Any]] = []

        stripped = user_message.strip()
        if stripped.lower() in {"/reset", "reset"}:
            self.reset()
            try:
                from agent.session import clear_session_log
                clear_session_log(self.run_dir, sid)
            except Exception:  # noqa: BLE001
                pass
            return AgentTurnResult(
                session_id=sid,
                user_message=user_message,
                assistant_message="Session reset. Chat history cleared.",
                duration_s=0.0,
            )
        if stripped.lower() in {"/help", "help"}:
            help_text = (
                "Here's what I can do on this scan:\n"
                "• Find & locate (yes/no + where, with detection boxes) — e.g. “Is there scaffolding?” / “Where is the crane?”\n"
                "• Count objects — e.g. “How many mobile cranes are on site?”\n"
                "• Show matching frames — e.g. “Show me water trucks”\n"
                "• Stock & materials — e.g. “How many rebar bundles?”\n"
                "• Full site report — e.g. “Generate a site report”\n"
                "Ask in plain English. Type /reset to clear chat history."
            )
            return AgentTurnResult(
                session_id=sid,
                user_message=user_message,
                assistant_message=help_text,
                duration_s=0.0,
            )

        types = self._types
        contents = list(self._history)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        tool_used: str | None = None
        tool_status: str | None = None
        tool_data: dict[str, Any] = {}
        refused = False
        final_text = ""

        self.plog.log("stage_start", "agent_turn", meta={"message": user_message[:200]}, session_id=sid)

        for _ in range(self.max_iterations):
            route_t0 = time.perf_counter()
            try:
                response = self._generate(contents, with_tools=True)
                route_status = "ok"
            except Exception:
                timings.append({
                    "step": "agent_route",
                    "duration_s": round(time.perf_counter() - route_t0, 3),
                    "status": "error",
                })
                raise
            timings.append({
                "step": "agent_route",
                "duration_s": round(time.perf_counter() - route_t0, 3),
                "status": route_status,
            })

            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.content:
                final_text = "No response from model."
                break

            parts = candidate.content.parts or []
            contents.append(candidate.content)

            function_calls = [p.function_call for p in parts if getattr(p, "function_call", None)]
            text_parts = [p.text for p in parts if getattr(p, "text", None)]

            if function_calls:
                fn = function_calls[0]
                name = fn.name or "unknown"
                args = dict(fn.args or {})
                tool_t0 = time.perf_counter()
                result: ToolResult = dispatch_tool(name, args, run_dir=self.run_dir, plog=self.plog)
                tool_s = round(time.perf_counter() - tool_t0, 3)
                tool_used = result.tool
                tool_status = result.status
                tool_data = result.data
                refused = result.status == "refused"

                timings.append({
                    "step": f"tool:{name}",
                    "duration_s": tool_s,
                    "status": result.status,
                })

                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=name,
                                response={"result": json.loads(tool_result_to_json(result))},
                            )
                        ],
                    )
                )

                if result.status in {"error", "refused"}:
                    final_text = _format_tool_failure(name, result)
                    break

                if result.status in {"ok", "degraded"} and name in {
                    "locate_object", "answer_presence", "count_stock_units",
                    "presence_coverage", "estimate_quantity", "generate_site_report",
                    "get_visual_evidence", "count_instances", "retrieve_frames", "parse_site_query",
                }:
                    final_text = result.message or ""
                    if name == "count_instances" and isinstance(result.data, dict):
                        final_text = (
                            f"Found {result.data.get('n_instances', 0)} tracked instance(s) "
                            f"of {result.data.get('target_label')}."
                        )
                    if name == "retrieve_frames" and isinstance(result.data, dict):
                        hits = result.data.get("hits") or []
                        final_text = (
                            f"Retrieved {len(hits)} frames"
                            + (f" (status={result.data.get('status')})" if result.data.get("status") != "ok" else "")
                            + ". Top: "
                            + ", ".join(f"{h['frame']} ({h['score']:.3f})" for h in hits[:5])
                            + "\nThumbnails are the best-yaw SigLIP crops (not detection overlays)."
                        )
                    if name == "generate_site_report" and isinstance(result.data, dict):
                        final_text = (
                            "Site report ready.\n"
                            "HTML: {html}\n"
                            "Preview:\n{preview}".format(
                                html=result.data.get("html_path"),
                                preview=(result.data.get("report_preview") or "")[:800],
                            )
                        )
                    if name == "parse_site_query" and isinstance(result.data, dict):
                        # Intermediate step — keep routing to an analysis tool.
                        continue
                    if name in {"locate_object", "answer_presence"} and result.message:
                        final_text = result.message
                    break
                continue

            final_text = "\n".join(t for t in text_parts if t).strip()
            if not final_text:
                final_text = "I could not produce a response."
            break
        else:
            final_text = final_text or "Stopped after max tool iterations."

        self._history = contents[-20:]
        total_s = round(time.perf_counter() - turn_t0, 3)
        self.plog.log(
            "stage_end",
            "agent_turn",
            status="refused" if refused else "ok",
            duration_s=total_s,
            meta={"tool_used": tool_used, "tool_status": tool_status},
            session_id=sid,
        )
        return AgentTurnResult(
            session_id=sid,
            user_message=user_message,
            assistant_message=final_text,
            tool_used=tool_used,
            tool_status=tool_status,
            tool_data=tool_data,
            refused=refused,
            timings=timings,
            duration_s=total_s,
        )

    def reset(self) -> None:
        self._history = []
