"""Structured process logging for Spatial GPT (tools + pipeline stages)."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterator


@dataclass
class ProcessLogger:
    """Append-only JSONL logger under ``{run_dir}/logs/process.jsonl``."""

    run_dir: Path
    run_id: str = ""
    session_id: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        if not self.run_id:
            self.run_id = self.run_dir.name
        (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self.run_dir / "logs" / "process.jsonl"

    def log(
        self,
        event: str,
        name: str,
        *,
        status: str = "ok",
        duration_s: float | None = None,
        meta: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> None:
        now = time.time()
        record: dict[str, Any] = {
            "ts": now,
            "ts_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "run_id": self.run_id,
            "session_id": session_id if session_id is not None else self.session_id,
            "event": event,
            "name": name,
            "status": status,
        }
        if duration_s is not None:
            record["duration_s"] = round(float(duration_s), 3)
        if meta:
            record["meta"] = meta
        line = json.dumps(record, default=str) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        event_prefix: str = "stage",
        meta: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Context manager that logs ``{event_prefix}_start`` / ``_end`` with duration."""
        start_meta = dict(meta or {})
        self.log(f"{event_prefix}_start", name, status="ok", meta=start_meta, session_id=session_id)
        t0 = time.perf_counter()
        ctx: dict[str, Any] = {"status": "ok", "meta": dict(start_meta)}
        try:
            yield ctx
        except Exception as exc:
            ctx["status"] = "error"
            ctx.setdefault("meta", {})["error"] = str(exc)
            duration_s = time.perf_counter() - t0
            self.log(
                f"{event_prefix}_end",
                name,
                status="error",
                duration_s=duration_s,
                meta=ctx.get("meta"),
                session_id=session_id,
            )
            raise
        else:
            duration_s = time.perf_counter() - t0
            self.log(
                f"{event_prefix}_end",
                name,
                status=str(ctx.get("status") or "ok"),
                duration_s=duration_s,
                meta=ctx.get("meta"),
                session_id=session_id,
            )

    def read_tail(self, n: int = 200) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-n:]:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def get_logger(run_dir: Path, *, session_id: str = "") -> ProcessLogger:
    return ProcessLogger(run_dir=Path(run_dir), session_id=session_id)
