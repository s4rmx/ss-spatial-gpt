"""API: project-level scan-vs-scan change analysis."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/compare", tags=["compare"])

WORK_DIR = Path(os.getenv("WORK_DIR", "outputs"))


def _run_dir(run_id: str) -> Path:
    return WORK_DIR / run_id


class CompareRequest(BaseModel):
    run_id_a: str = Field(..., min_length=1)
    run_id_b: str = Field(..., min_length=1)


@router.get("")
def list_comparisons() -> dict[str, Any]:
    from compare.store import load_index

    return {"comparisons": load_index()}


@router.get("/{cmp_id}")
def get_comparison(cmp_id: str) -> dict[str, Any]:
    from compare.store import artifact_flags, load_comparison

    data = load_comparison(cmp_id)
    if not data:
        raise HTTPException(status_code=404, detail="Comparison not found")
    flags = artifact_flags(cmp_id)
    return {**data, **flags}


@router.post("")
def create_comparison(req: CompareRequest) -> dict[str, Any]:
    from compare.analyze import run_compare
    from compare.report import persist_change_artifacts
    from compare.store import comparison_dir, save_comparison
    from workplan.audit import log_project

    a = req.run_id_a.strip()
    b = req.run_id_b.strip()
    if a == b:
        raise HTTPException(status_code=400, detail="Select two different runs")
    dir_a = _run_dir(a)
    dir_b = _run_dir(b)
    if not dir_a.is_dir():
        raise HTTPException(status_code=404, detail=f"Run {a} not found")
    if not dir_b.is_dir():
        raise HTTPException(status_code=404, detail=f"Run {b} not found")

    t0 = time.perf_counter()
    log_project("stage_start", "compare_scans", meta={"run_id_a": a, "run_id_b": b})
    try:
        meta, analysis = run_compare(dir_a, dir_b)
        saved = save_comparison(meta, analysis)
        saved = persist_change_artifacts(comparison_dir(meta["cmp_id"]), saved)
        import json

        json_path = comparison_dir(meta["cmp_id"]) / "change_analysis.json"
        json_path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except ValueError as exc:
        log_project(
            "stage_end",
            "compare_scans",
            status="error",
            duration_s=time.perf_counter() - t0,
            meta={"error": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        log_project(
            "stage_end",
            "compare_scans",
            status="error",
            duration_s=time.perf_counter() - t0,
            meta={"error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_project(
        "stage_end",
        "compare_scans",
        status="ok",
        duration_s=time.perf_counter() - t0,
        meta={"cmp_id": meta["cmp_id"]},
    )
    flags = {
        "html_ready": bool(saved.get("html_ready")),
        "pdf_ready": bool(saved.get("pdf_ready")),
        "json_ready": True,
    }
    return {**saved, **flags}


@router.get("/{cmp_id}/pdf")
def download_pdf(cmp_id: str):
    from compare.store import comparison_dir

    path = comparison_dir(cmp_id) / "change_analysis.pdf"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF not generated yet")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"{cmp_id}_change_analysis.pdf",
    )


@router.get("/{cmp_id}/html")
def download_html(cmp_id: str):
    from compare.store import comparison_dir

    path = comparison_dir(cmp_id) / "change_analysis.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="HTML not generated yet")
    return FileResponse(
        path,
        media_type="text/html",
        filename=f"{cmp_id}_change_analysis.html",
    )
