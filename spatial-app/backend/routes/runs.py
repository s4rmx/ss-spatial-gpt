"""
Run management + chat + logs API routes.

Endpoints:
  POST /runs                     — bootstrap run (extract frames, optional seed parse)
  GET  /runs                    — list runs
  GET  /runs/{run_id}           — get run results
  GET  /runs/{run_id}/status    — SSE progress
  POST /runs/{run_id}/chat      — agent turn
  GET  /runs/{run_id}/chat/sessions
  GET  /runs/{run_id}/logs
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter(prefix="/runs", tags=["runs"])

WORK_DIR = Path(os.getenv("WORK_DIR", "outputs"))

# In-memory orchestrators keyed by (run_id, session_id)
_ORCH: dict[str, Any] = {}


def _run_dir(run_id: str) -> Path:
    return WORK_DIR / run_id


def _orch_key(run_id: str, session_id: str) -> str:
    return f"{run_id}::{session_id}"


class StartRunRequest(BaseModel):
    input_path: str
    query: str | None = None  # seed query only — does not auto-run full count
    scan_date: str | None = None  # ISO date of the site walk (for workplan progress)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ScanDateRequest(BaseModel):
    scan_date: str


def _list_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not WORK_DIR.exists():
        return runs
    for d in sorted(WORK_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        status_path = d / "status.json"
        result_path = d / "result.json"
        instances_path = d / "instances.json"
        report_status_path = d / "report_status.json"
        status: dict[str, Any] = {}
        result: dict[str, Any] = {}
        report_status: dict[str, Any] = {}
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text())
            except Exception:  # noqa: BLE001
                pass
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text())
            except Exception:  # noqa: BLE001
                pass
        if report_status_path.exists():
            try:
                report_status = json.loads(report_status_path.read_text())
            except Exception:  # noqa: BLE001
                pass

        instances_count = (result.get("instances") or {}).get("totals", {}).get("instances")
        if instances_count is None and instances_path.exists():
            try:
                inst = json.loads(instances_path.read_text())
                instances_count = (inst.get("totals") or {}).get("instances") or len(inst.get("instances") or [])
            except Exception:  # noqa: BLE001
                instances_count = None

        html_path = d / "report" / "site_report.html"
        pdf_path = d / "report" / "site_report.pdf"
        report_state = str(report_status.get("status") or "")
        has_report = report_state in ("done", "ok") or html_path.is_file() or pdf_path.is_file()
        syn_path = d / "scene" / "site_synthesis.json"
        if not has_report and syn_path.is_file():
            has_report = True
            report_state = report_state or "done"

        qr = result.get("query_result") or {}
        scan_date = status.get("scan_date") or result.get("scan_date")
        runs.append({
            "run_id": d.name,
            "stage": status.get("stage", "unknown"),
            "percent": status.get("percent", 0),
            "message": status.get("message", ""),
            "target_label": result.get("target_label") or qr.get("target_label", ""),
            "query": result.get("seed_query") or result.get("query", ""),
            "total_frames": result.get("total_frames"),
            "instances_count": instances_count,
            "elapsed_seconds": result.get("elapsed_seconds"),
            "mtime": d.stat().st_mtime,
            "scan_date": scan_date,
            "has_report": has_report,
            "report_status": report_state or ("done" if has_report else "not_generated"),
            "n_stations": report_status.get("n_stations"),
            "pdf_ready": bool(pdf_path.is_file()) or bool(report_status.get("pdf_ready")),
            "coverage_fraction": report_status.get("coverage_fraction"),
        })
    return runs


@router.get("")
def list_runs() -> list[dict[str, Any]]:
    return _list_runs()


@router.post("")
def start_run(req: StartRunRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Bootstrap only: extract frames (+ optional seed parse). Chat drives analysis."""
    from datetime import date

    run_id = f"run_{int(time.time() * 1000)}"
    run_dir = _run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    scan_date = (req.scan_date or "").strip() or date.today().isoformat()
    # Persist scan date early so listing works before bootstrap finishes
    (run_dir / "status.json").write_text(
        json.dumps({
            "stage": "bootstrap",
            "percent": 0,
            "message": "Starting…",
            "scan_date": scan_date,
            "updated_at": time.time(),
        })
    )

    def _bootstrap():
        from pipeline.stages import bootstrap_run
        try:
            bootstrap_run(
                input_path=Path(req.input_path),
                run_dir=run_dir,
                seed_query=req.query,
                scan_date=scan_date,
            )
        except Exception as exc:  # noqa: BLE001
            (run_dir / "status.json").write_text(
                json.dumps({
                    "stage": "error", "percent": 0,
                    "message": str(exc), "scan_date": scan_date, "updated_at": time.time(),
                })
            )

    background_tasks.add_task(_bootstrap)
    return {
        "run_id": run_id,
        "status": "bootstrapping",
        "run_dir": str(run_dir),
        "scan_date": scan_date,
        "note": "Frames are extracting. Open the run and use Chat to analyze.",
    }


@router.get("/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    result_path = run_dir / "result.json"
    status_path = run_dir / "status.json"
    result: dict[str, Any] = {}
    status: dict[str, Any] = {}
    if result_path.exists():
        result = json.loads(result_path.read_text())
    if status_path.exists():
        status = json.loads(status_path.read_text())
    latest_evidence = {}
    ev_path = run_dir / "latest_evidence.json"
    if ev_path.exists():
        try:
            latest_evidence = json.loads(ev_path.read_text())
        except json.JSONDecodeError:
            latest_evidence = {}
    return {
        **result,
        "status": status,
        "run_id": run_id,
        "scan_date": result.get("scan_date") or status.get("scan_date"),
        "latest_evidence": latest_evidence,
    }


@router.patch("/{run_id}/scan-date")
def update_scan_date(run_id: str, req: ScanDateRequest) -> dict[str, Any]:
    """Update the as-of scan date for workplan progress (status.json + result.json)."""
    import re
    from datetime import date as date_cls

    from workplan.audit import log_both

    run_dir = _run_dir(run_id)
    if not run_dir.is_dir() or run_id.startswith("_"):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    raw = (req.scan_date or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        raise HTTPException(status_code=400, detail="scan_date must be YYYY-MM-DD")
    try:
        date_cls.fromisoformat(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid scan_date") from exc

    old: str | None = None
    for fname in ("status.json", "result.json"):
        path = run_dir / fname
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        if not isinstance(data, dict):
            data = {}
        if old is None and data.get("scan_date"):
            old = str(data.get("scan_date"))
        data["scan_date"] = raw
        if fname == "status.json":
            data["updated_at"] = time.time()
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    log_both(
        run_id,
        "scan_date_update",
        "scan_date",
        status="ok",
        meta={"old": old, "new": raw},
    )
    return {"run_id": run_id, "scan_date": raw, "previous_scan_date": old}


@router.get("/{run_id}/status")
async def stream_status(run_id: str):
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    async def _sse() -> AsyncGenerator[str, None]:
        import asyncio
        status_path = run_dir / "status.json"
        last_pct = -1
        for _ in range(300):
            if status_path.exists():
                try:
                    data = json.loads(status_path.read_text())
                    pct = data.get("percent", 0)
                    if pct != last_pct:
                        yield f"data: {json.dumps(data)}\n\n"
                        last_pct = pct
                    if data.get("stage") in ("done", "error", "ready"):
                        break
                except Exception:  # noqa: BLE001
                    pass
            await asyncio.sleep(1.0)
        yield "data: {\"stage\": \"closed\"}\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


@router.post("/{run_id}/chat")
def chat(run_id: str, req: ChatRequest) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    from agent.orchestrator import SiteAgentOrchestrator
    from agent.session import log_turn, new_session_id

    session_id = (req.session_id or "").strip() or new_session_id()
    key = _orch_key(run_id, session_id)
    orch = _ORCH.get(key)
    if orch is None:
        orch = SiteAgentOrchestrator(run_dir, session_id=session_id)
        _ORCH[key] = orch

    try:
        turn = orch.run_turn(req.message, session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Don't persist /reset as a normal turn (history already cleared)
    if (req.message or "").strip().lower() not in {"/reset", "reset"}:
        log_turn(run_dir, turn)
    else:
        # Drop in-memory orch so next message starts a fresh session id from client
        _ORCH.pop(key, None)

    return {
        "session_id": turn.session_id,
        "assistant_message": turn.assistant_message,
        "tool_used": turn.tool_used,
        "tool_status": turn.tool_status,
        "tool_data": turn.tool_data,
        "refused": turn.refused,
        "timings": turn.timings,
        "duration_s": turn.duration_s,
    }


@router.get("/{run_id}/chat/sessions")
def chat_sessions(run_id: str) -> list[dict[str, Any]]:
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    from agent.session import list_sessions
    return list_sessions(run_dir)


@router.get("/{run_id}/chat/sessions/{session_id}")
def get_chat_session(run_id: str, session_id: str) -> dict[str, Any]:
    """Return persisted chat bubbles for a session (survives page refresh / server restart)."""
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    from agent.session import load_session_turns, session_messages_for_ui

    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id is required")
    turns = load_session_turns(run_dir, sid)
    if not turns:
        raise HTTPException(status_code=404, detail=f"Session {sid} not found")
    return {
        "run_id": run_id,
        "session_id": sid,
        "turns": len(turns),
        "messages": session_messages_for_ui(turns),
    }


@router.delete("/{run_id}/chat/sessions/{session_id}")
def delete_chat_session(run_id: str, session_id: str) -> dict[str, Any]:
    """Delete a persisted chat thread (and drop any in-memory orchestrator)."""
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    from agent.session import clear_session_log, session_log_path

    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id is required")
    path = session_log_path(run_dir, sid)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Session {sid} not found")
    clear_session_log(run_dir, sid)
    _ORCH.pop(_orch_key(run_id, sid), None)
    return {"run_id": run_id, "session_id": sid, "deleted": True}


@router.get("/{run_id}/logs")
def get_logs(run_id: str, limit: int = 200) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    from agent.logging import get_logger
    from agent.session import list_sessions
    plog = get_logger(run_dir)
    return {
        "run_id": run_id,
        "process_log_path": str(plog.path),
        "events": plog.read_tail(limit),
        "sessions": list_sessions(run_dir),
    }
