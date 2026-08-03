"""Append-only process timing logs for a VPA run.

Writes:
  {run_dir}/logs/process.log   — human greppable lines
  {run_dir}/logs/process.jsonl — one JSON event per line
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _fmt_kv(key: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        text = f"{value:.3f}"
    else:
        text = str(value).replace("\n", " ").replace('"', "'")
        if " " in text or "=" in text:
            text = f'"{text}"'
    return f"{key}={text}"


@dataclass
class _SpanToken:
    token_id: str
    scope: str
    step: str | None
    t0: float
    fields: dict[str, Any] = field(default_factory=dict)


class ProcessLogger:
    """Thread-safe process logger. Write failures never raise to callers."""

    def __init__(self, run_dir: Path, run_id: str | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id or self.run_dir.name
        self.logs_dir = self.run_dir / "logs"
        self.log_path = self.logs_dir / "process.log"
        self.jsonl_path = self.logs_dir / "process.jsonl"
        self._lock = threading.Lock()
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[process_log] mkdir failed: {exc}", file=sys.stderr)

    def _write(self, payload: dict[str, Any]) -> None:
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            ts = payload.setdefault("ts", _utc_now())
            payload.setdefault("run_id", self.run_id)

            # Human line
            parts = [ts, payload.get("scope", "?")]
            for key in (
                "session_id",
                "turn",
                "stage",
                "step",
                "event",
                "status",
                "duration_ms",
                "duration_s",
                "query",
                "detail",
                "message",
            ):
                if key in payload and payload[key] not in (None, ""):
                    kv = _fmt_kv(key if key != "session_id" else "session", payload[key])
                    if kv:
                        parts.append(kv)
            line = "  ".join(parts) + "\n"

            with self._lock:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            print(f"[process_log] write failed: {exc}", file=sys.stderr)

    def event(self, scope: str, event: str, **fields: Any) -> None:
        payload = {"scope": scope, "event": event, **fields}
        self._write(payload)

    def start(self, scope: str, step: str | None = None, **fields: Any) -> _SpanToken:
        token = _SpanToken(
            token_id=str(uuid.uuid4()),
            scope=scope,
            step=step,
            t0=time.perf_counter(),
            fields=dict(fields),
        )
        payload: dict[str, Any] = {
            "scope": scope,
            "event": "start",
            "span_id": token.token_id,
            **fields,
        }
        if step:
            payload["step"] = step
        self._write(payload)
        return token

    def end(self, token: _SpanToken, status: str = "ok", **fields: Any) -> float:
        elapsed_s = time.perf_counter() - token.t0
        duration_ms = round(elapsed_s * 1000.0, 3)
        duration_s = round(elapsed_s, 3)
        payload: dict[str, Any] = {
            "scope": token.scope,
            "event": "end",
            "span_id": token.token_id,
            "status": status,
            "duration_ms": duration_ms,
            "duration_s": duration_s,
            **token.fields,
            **fields,
        }
        if token.step:
            payload["step"] = token.step
        self._write(payload)
        return duration_ms

    @contextmanager
    def span(self, scope: str, step: str | None = None, **fields: Any) -> Iterator[_SpanToken]:
        token = self.start(scope, step, **fields)
        status = "ok"
        extra: dict[str, Any] = {}
        try:
            yield token
        except Exception as exc:
            status = "error"
            extra["message"] = str(exc)
            raise
        finally:
            self.end(token, status=status, **extra)
