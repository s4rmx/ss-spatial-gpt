"""Workplan API: upload, edit, AI expand, progress assess."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

router = APIRouter(prefix="/workplan", tags=["workplan"])

WORK_DIR = Path(os.getenv("WORK_DIR", "outputs"))


def _run_dir(run_id: str) -> Path:
    return WORK_DIR / run_id


class ExpandRequest(BaseModel):
    force: bool = False


class AssessRequest(BaseModel):
    run_id: str


class WorkplanPut(BaseModel):
    version: int = 1
    source_filename: str | None = None
    updated_at: str | None = None
    expanded_at: str | None = None
    milestones: list[dict[str, Any]] = Field(default_factory=list)


def _changed_date_ids(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[str]:
    prev = {str(m.get("id")): m for m in before if m.get("id")}
    changed: list[str] = []
    for m in after:
        mid = str(m.get("id") or "")
        if not mid:
            continue
        old = prev.get(mid) or {}
        if (old.get("start_date") != m.get("start_date")) or (old.get("end_date") != m.get("end_date")):
            changed.append(mid)
    return changed


@router.get("")
def get_workplan() -> dict[str, Any]:
    from workplan.store import load_workplan
    return load_workplan()


@router.put("")
def put_workplan(body: WorkplanPut) -> dict[str, Any]:
    from workplan.audit import log_project
    from workplan.store import load_workplan, save_workplan

    t0 = time.perf_counter()
    prior = load_workplan()
    payload = body.model_dump()
    saved = save_workplan(payload)
    changed = _changed_date_ids(prior.get("milestones") or [], saved.get("milestones") or [])
    log_project(
        "workplan_save",
        "workplan",
        status="ok",
        duration_s=time.perf_counter() - t0,
        meta={
            "n_milestones": len(saved.get("milestones") or []),
            "date_changed_ids": changed[:40],
            "n_date_changes": len(changed),
        },
    )
    return saved


@router.post("/upload")
async def upload_workplan(file: UploadFile = File(...)) -> dict[str, Any]:
    from workplan.audit import log_project
    from workplan.store import parse_csv, save_workplan

    t0 = time.perf_counter()
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        plan = parse_csv(text, source_filename=file.filename)
    except ValueError as exc:
        log_project(
            "workplan_upload",
            "workplan",
            status="error",
            meta={"filename": file.filename, "error": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved = save_workplan(plan)
    log_project(
        "workplan_upload",
        "workplan",
        status="ok",
        duration_s=time.perf_counter() - t0,
        meta={
            "filename": file.filename,
            "n_milestones": len(saved.get("milestones") or []),
        },
    )
    return saved


@router.post("/expand")
def expand_workplan(req: ExpandRequest | None = None) -> dict[str, Any]:
    from workplan.audit import log_project
    from workplan.expand import expand_milestones
    from workplan.store import load_workplan, save_workplan

    force = bool(req.force) if req else False
    plan = load_workplan()
    if not plan.get("milestones"):
        raise HTTPException(status_code=400, detail="Upload a workplan CSV first")
    t0 = time.perf_counter()
    try:
        expanded = expand_milestones(plan, force=force)
        saved = save_workplan(expanded)
    except RuntimeError as exc:
        log_project(
            "workplan_expand",
            "workplan",
            status="error",
            duration_s=time.perf_counter() - t0,
            meta={"force": force, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    log_project(
        "workplan_expand",
        "workplan",
        status="ok",
        duration_s=time.perf_counter() - t0,
        meta={
            "force": force,
            "n_milestones": len(saved.get("milestones") or []),
            "mode": "rewrite_all" if force else "fill_empty",
        },
    )
    return saved


@router.post("/assess")
def assess_workplan(req: AssessRequest) -> dict[str, Any]:
    from workplan.audit import log_both
    from workplan.assess import assess_against_run, persist_assessment_artifacts
    from workplan.store import load_workplan, save_progress

    run_id = (req.run_id or "").strip()
    if not run_id:
        raise HTTPException(status_code=400, detail="run_id is required")
    run_dir = _run_dir(run_id)
    if not run_dir.is_dir() or run_id.startswith("_"):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    plan = load_workplan()
    if not plan.get("milestones"):
        raise HTTPException(status_code=400, detail="Upload a workplan CSV first")

    t0 = time.perf_counter()
    log_both(run_id, "stage_start", "workplan_assess", meta={"run_id": run_id})
    try:
        assessment = assess_against_run(plan, run_dir)
        saved = save_progress(run_id, assessment)
        persist_assessment_artifacts(run_dir, saved)
    except ValueError as exc:
        log_both(
            run_id,
            "stage_end",
            "workplan_assess",
            status="error",
            duration_s=time.perf_counter() - t0,
            meta={"error": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        log_both(
            run_id,
            "stage_end",
            "workplan_assess",
            status="error",
            duration_s=time.perf_counter() - t0,
            meta={"error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_both(
        run_id,
        "stage_end",
        "workplan_assess",
        status="ok",
        duration_s=time.perf_counter() - t0,
        meta={
            "overall_pct": saved.get("overall_pct"),
            "milestone_count": saved.get("milestone_count"),
            "scan_date": saved.get("scan_date"),
        },
    )
    return saved


@router.get("/progress")
def get_progress(run_id: str | None = None) -> dict[str, Any]:
    from workplan.store import load_progress, progress_dir

    if run_id:
        data = load_progress(run_id)
        if not data:
            # Fallback to run-local copy
            run_path = _run_dir(run_id) / "report" / "progress_assessment.json"
            if run_path.is_file():
                try:
                    return json.loads(run_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    pass
            raise HTTPException(status_code=404, detail="No progress assessment for this run")
        return data

    root = progress_dir()
    if not root.is_dir():
        return {"assessments": []}
    files = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    assessments: list[dict[str, Any]] = []
    for p in files[:20]:
        try:
            assessments.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    latest = assessments[0] if assessments else None
    return {"latest": latest, "assessments": assessments}
