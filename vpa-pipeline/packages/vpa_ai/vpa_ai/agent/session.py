"""Session logging for vpa-ai chat."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vpa_ai.agent.orchestrator import AgentTurnResult
from vpa_ai.config import Settings
from vpa_ai.io.storage import append_jsonl


def new_session_id() -> str:
    return str(uuid.uuid4())


def session_log_path(settings: Settings, session_id: str) -> Path:
    return settings.ai_dir() / "agent_sessions" / f"{session_id}.jsonl"


def log_turn(settings: Settings, turn: AgentTurnResult) -> None:
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": turn.session_id,
        "user_message": turn.user_message,
        "assistant_message": turn.assistant_message,
        "tool_used": turn.tool_used,
        "tool_status": turn.tool_status,
        "tool_data": turn.tool_data,
        "refused": turn.refused,
        "timings": turn.timings,
        "duration_ms": turn.duration_ms,
    }
    append_jsonl(session_log_path(settings, turn.session_id), record)
