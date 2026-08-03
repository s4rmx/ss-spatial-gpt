"""Gemini tool-calling orchestrator for vpa-ai chat."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from vpa_ai.agent.system_prompt import VPA_AGENT_SYSTEM_INSTRUCTION
from vpa_ai.agent.tools import TOOL_SCHEMAS, dispatch_tool, tool_result_to_json
from vpa_ai.config import Settings
from vpa_ai.net_dns import is_dns_error, prefer_ipv4_dns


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
    duration_ms: float = 0.0


class VpaAgentOrchestrator:
    """Routes NL requests to one of three approved VPA tools via Gemini function calling."""

    def __init__(self, settings: Settings) -> None:
        prefer_ipv4_dns()
        settings.require_api_key()
        self.settings = settings
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=settings.gemini_api_key)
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

    def _generate(self, contents: list[Any], *, with_tools: bool = True) -> Any:
        types = self._types
        config_kw: dict[str, Any] = {
            "system_instruction": VPA_AGENT_SYSTEM_INSTRUCTION,
            "temperature": 0.2,
        }
        if with_tools:
            config_kw["tools"] = self._tools
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                return self._client.models.generate_content(
                    model=self.settings.agent_model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kw),
                )
            except Exception as exc:
                last_err = exc
                if is_dns_error(exc) and attempt < 3:
                    prefer_ipv4_dns()
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Gemini agent call failed: {last_err}")

    def run_turn(self, user_message: str, session_id: str) -> AgentTurnResult:
        prefer_ipv4_dns()
        turn_t0 = time.perf_counter()
        timings: list[dict[str, Any]] = []

        types = self._types
        contents = list(self._history)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        tool_used: str | None = None
        tool_status: str | None = None
        tool_data: dict[str, Any] = {}
        refused = False
        final_text = ""

        for _ in range(self.settings.agent_max_iterations):
            route_t0 = time.perf_counter()
            route_status = "ok"
            try:
                response = self._generate(contents, with_tools=True)
            except Exception:
                route_status = "error"
                timings.append(
                    {
                        "step": "agent_route",
                        "duration_ms": round((time.perf_counter() - route_t0) * 1000.0, 3),
                        "status": route_status,
                    }
                )
                raise
            timings.append(
                {
                    "step": "agent_route",
                    "duration_ms": round((time.perf_counter() - route_t0) * 1000.0, 3),
                    "status": route_status,
                }
            )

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
                result = dispatch_tool(self.settings, name, args)
                tool_ms = round((time.perf_counter() - tool_t0) * 1000.0, 3)
                tool_used = result.tool
                tool_status = result.status
                tool_data = result.data
                refused = result.status == "refused"

                step_timing: dict[str, Any] = {
                    "step": f"tool:{name}",
                    "duration_ms": tool_ms,
                    "status": result.status,
                }
                nested = []
                if isinstance(tool_data, dict):
                    nested = tool_data.pop("_timings", None) or []
                if nested:
                    step_timing["substeps"] = nested
                timings.append(step_timing)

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

                # Prefer tool answer immediately — avoids a second Gemini round-trip
                # that often fails under flaky Docker DNS.
                if name == "query_pair" and result.status == "ok" and result.data.get("answer"):
                    final_text = str(result.data["answer"])
                    break
                if name == "get_visual_evidence" and result.status == "ok":
                    final_text = result.message or "Visual evidence ready."
                    if result.data:
                        final_text += "\n" + json.dumps(result.data, indent=2)[:2000]
                    break
                continue

            final_text = "\n".join(t for t in text_parts if t).strip()
            if not final_text:
                final_text = "I could not produce a response."
            break
        else:
            final_text = "Stopped after max tool iterations."

        self._history = contents[-20:]
        total_ms = round((time.perf_counter() - turn_t0) * 1000.0, 3)
        return AgentTurnResult(
            session_id=session_id,
            user_message=user_message,
            assistant_message=final_text,
            tool_used=tool_used,
            tool_status=tool_status,
            tool_data=tool_data,
            refused=refused,
            timings=timings,
            duration_ms=total_ms,
        )

    def reset(self) -> None:
        self._history = []
