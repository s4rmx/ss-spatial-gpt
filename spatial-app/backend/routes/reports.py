"""
Report generation and download routes.

Endpoints:
  POST /runs/{run_id}/report  — trigger report generation (scene understanding + HTML + PDF)
  GET  /runs/{run_id}/report  — get report status / metadata
  GET  /runs/{run_id}/report/html — serve HTML report
  GET  /runs/{run_id}/report/pdf  — serve PDF report
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, JSONResponse

router = APIRouter(prefix="/runs", tags=["reports"])

WORK_DIR = Path(os.getenv("WORK_DIR", "outputs"))


def _run_dir(run_id: str) -> Path:
    return WORK_DIR / run_id


@router.post("/{run_id}/report")
def generate_report(run_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Thin alias for the generate_site_report agent tool."""
    run_dir = _run_dir(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    frames_dir = run_dir / "frames"
    if not frames_dir.is_dir():
        raise HTTPException(status_code=400, detail="Bootstrap the run (extract frames) before generating a report")

    def _build_report():
        from agent.tools import dispatch_tool
        from agent.logging import get_logger
        try:
            (run_dir / "report_status.json").write_text(
                json.dumps({"status": "running", "message": "Generating site report…", "ts": time.time()})
            )
            result = dispatch_tool("generate_site_report", {}, run_dir=run_dir, plog=get_logger(run_dir))
            (run_dir / "report_status.json").write_text(json.dumps({
                "status": result.status if result.status != "ok" else "done",
                "message": result.message,
                **(result.data or {}),
                "ts": time.time(),
            }, default=str))
        except Exception as exc:  # noqa: BLE001
            (run_dir / "report_status.json").write_text(
                json.dumps({"status": "error", "message": str(exc), "ts": time.time()})
            )

    background_tasks.add_task(_build_report)
    return {"run_id": run_id, "status": "report_started"}


@router.get("/{run_id}/report")
def get_report_status(run_id: str) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    status_path = run_dir / "report_status.json"
    if not status_path.exists():
        return {"run_id": run_id, "status": "not_generated"}
    return json.loads(status_path.read_text())


@router.get("/{run_id}/report/html")
def serve_html_report(run_id: str):
    """Serve HTML from the StaticFiles mount so relative ../evidence/ assets resolve."""
    from fastapi.responses import RedirectResponse

    html_path = _run_dir(run_id) / "report" / "site_report.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML report not yet generated")
    # Prefer /outputs/... so <img src="../evidence/..."> and <base> resolve correctly
    # when the report is viewed in the dashboard iframe.
    return RedirectResponse(url=f"/outputs/{run_id}/report/site_report.html", status_code=307)


@router.get("/{run_id}/report/pdf")
def serve_pdf_report(run_id: str):
    """Download the baked PDF report (reportlab). Does not fall back to HTML."""
    run_dir = _run_dir(run_id)
    pdf_path = run_dir / "report" / "site_report.pdf"
    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="PDF not yet generated. Generate a site report first (requires reportlab).",
        )
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename=f"{run_id}_site_report.pdf",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_site_report.pdf"'},
    )


def _load_run_progress(run_id: str) -> dict[str, Any] | None:
    run_dir = _run_dir(run_id)
    local = run_dir / "report" / "progress_assessment.json"
    if local.is_file():
        try:
            return json.loads(local.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    from workplan.store import load_progress
    return load_progress(run_id)


@router.get("/{run_id}/progress")
def get_run_progress(run_id: str) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    if not run_dir.is_dir() or run_id.startswith("_"):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    data = _load_run_progress(run_id)
    html_ready = (run_dir / "report" / "progress_report.html").is_file()
    pdf_ready = (run_dir / "report" / "progress_report.pdf").is_file()
    site_pdf = (run_dir / "report" / "site_report.pdf").is_file()
    site_html = (run_dir / "report" / "site_report.html").is_file()
    if not data:
        return {
            "run_id": run_id,
            "status": "not_assessed",
            "progress_html_ready": False,
            "progress_pdf_ready": False,
            "site_report_pdf_ready": site_pdf,
            "site_report_html_ready": site_html,
        }
    return {
        **data,
        "status": "ready",
        "progress_html_ready": html_ready,
        "progress_pdf_ready": pdf_ready,
        "site_report_pdf_ready": site_pdf,
        "site_report_html_ready": site_html,
    }


@router.post("/{run_id}/progress/regen")
def regen_progress_report(run_id: str) -> dict[str, Any]:
    """Regenerate HTML/PDF from an existing assessment JSON."""
    run_dir = _run_dir(run_id)
    if not run_dir.is_dir() or run_id.startswith("_"):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    data = _load_run_progress(run_id)
    if not data:
        raise HTTPException(status_code=404, detail="No progress assessment — run Assess first")
    from workplan.assess import persist_assessment_artifacts
    from workplan.audit import log_both

    persist_assessment_artifacts(run_dir, data)
    log_both(run_id, "progress_report_regen", "progress_report", status="ok")
    return get_run_progress(run_id)


@router.get("/{run_id}/progress/html")
def serve_progress_html(run_id: str):
    from fastapi.responses import RedirectResponse

    html_path = _run_dir(run_id) / "report" / "progress_report.html"
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="Progress report HTML not found — Assess first")
    return RedirectResponse(url=f"/outputs/{run_id}/report/progress_report.html", status_code=307)


@router.get("/{run_id}/progress/pdf")
def serve_progress_pdf(run_id: str):
    pdf_path = _run_dir(run_id) / "report" / "progress_report.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Progress PDF not found — Assess first")
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename=f"{run_id}_progress_report.pdf",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_progress_report.pdf"'},
    )
