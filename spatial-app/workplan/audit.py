"""Project + run dual logging for workplan / progress / scan-date actions."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_LOCK = threading.Lock()


def work_dir() -> Path:
    return Path(os.getenv("WORK_DIR", "outputs"))


def project_audit_path() -> Path:
    return work_dir() / "_project" / "logs" / "audit.jsonl"


def log_project(
    event: str,
    name: str,
    *,
    status: str = "ok",
    duration_s: float | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Append to outputs/_project/logs/audit.jsonl."""
    path = project_audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    record: dict[str, Any] = {
        "ts": now,
        "ts_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "run_id": "_project",
        "event": event,
        "name": name,
        "status": status,
    }
    if duration_s is not None:
        record["duration_s"] = round(float(duration_s), 3)
    if meta:
        record["meta"] = meta
    line = json.dumps(record, default=str) + "\n"
    with _LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def log_run(
    run_id: str,
    event: str,
    name: str,
    *,
    status: str = "ok",
    duration_s: float | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Append to outputs/<run_id>/logs/process.jsonl when the run exists."""
    rid = (run_id or "").strip()
    if not rid or rid.startswith("_"):
        return
    run_path = work_dir() / rid
    if not run_path.is_dir():
        return
    try:
        from agent.logging import ProcessLogger
        ProcessLogger(run_dir=run_path).log(
            event,
            name,
            status=status,
            duration_s=duration_s,
            meta=meta,
        )
    except Exception:  # noqa: BLE001
        pass


def log_both(
    run_id: str,
    event: str,
    name: str,
    *,
    status: str = "ok",
    duration_s: float | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Log to project audit and the run process log."""
    log_project(event, name, status=status, duration_s=duration_s, meta=meta)
    log_run(run_id, event, name, status=status, duration_s=duration_s, meta=meta)
