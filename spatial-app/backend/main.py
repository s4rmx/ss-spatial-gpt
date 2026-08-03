"""FastAPI backend for the Spatial GPT dashboard."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

from backend.routes.runs import router as runs_router
from backend.routes.reports import router as reports_router
from backend.routes.workplan import router as workplan_router
from backend.routes.compare import router as compare_router

app = FastAPI(title="Spatial GPT", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(runs_router, prefix="/api")
app.include_router(reports_router, prefix="/api")
app.include_router(workplan_router, prefix="/api")
app.include_router(compare_router, prefix="/api")


@app.get("/api/health")
def health():
    return {"status": "ok", "work_dir": os.getenv("WORK_DIR", "outputs")}


# Serve run outputs (overlays, evidence images) as static files
work_dir = Path(os.getenv("WORK_DIR", "outputs"))
work_dir.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(work_dir)), name="outputs")
