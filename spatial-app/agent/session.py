"""Session logging helpers for Spatial GPT chat."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.orchestrator import AgentTurnResult


def new_session_id() -> str:
    return str(uuid.uuid4())


def session_log_path(run_dir: Path, session_id: str) -> Path:
    return Path(run_dir) / "ai" / "agent_sessions" / f"{session_id}.jsonl"


def log_turn(run_dir: Path, turn: AgentTurnResult) -> Path:
    path = session_log_path(run_dir, turn.session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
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
        "duration_s": turn.duration_s,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


def load_session_turns(run_dir: Path, session_id: str) -> list[dict[str, Any]]:
    """Load persisted turns for a session (UI + agent hydration)."""
    path = session_log_path(run_dir, session_id)
    if not path.is_file():
        return []
    turns: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                turns.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return turns


def session_messages_for_ui(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten turns into alternating user/assistant chat bubbles for the frontend."""
    messages: list[dict[str, Any]] = []
    for turn in turns:
        user = str(turn.get("user_message") or "").strip()
        if user and user.lower() not in {"/reset", "reset"}:
            messages.append({"role": "user", "text": user})
        assistant = str(turn.get("assistant_message") or "").strip()
        if assistant:
            messages.append({
                "role": "assistant",
                "text": assistant,
                "tool_used": turn.get("tool_used"),
                "tool_status": turn.get("tool_status"),
                "duration_s": turn.get("duration_s"),
                "tool_data": turn.get("tool_data") or {},
            })
    return messages


def clear_session_log(run_dir: Path, session_id: str) -> None:
    path = session_log_path(run_dir, session_id)
    if path.is_file():
        path.unlink()


def _session_title_from_turns(turns: list[dict[str, Any]]) -> str:
    for turn in turns:
        user = str(turn.get("user_message") or "").strip()
        if user and user.lower() not in {"/reset", "reset", "/help", "help"}:
            return user[:80]
    for turn in turns:
        assistant = str(turn.get("assistant_message") or "").strip()
        if assistant:
            return assistant[:80]
    return "New chat"


def list_sessions(run_dir: Path) -> list[dict[str, Any]]:
    root = Path(run_dir) / "ai" / "agent_sessions"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        turns: list[dict[str, Any]] = []
        last_ts = None
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    turns.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            if turns:
                last_ts = turns[-1].get("ts")
        except OSError:
            continue
        if not turns:
            continue
        out.append({
            "session_id": p.stem,
            "turns": len(turns),
            "last_ts": last_ts,
            "title": _session_title_from_turns(turns),
            "path": str(p),
        })
    return out
