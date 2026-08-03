"""Persistence for project-level scan comparisons under outputs/_project/comparisons/."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def work_dir() -> Path:
    return Path(os.getenv("WORK_DIR", "outputs"))


def project_dir() -> Path:
    return work_dir() / "_project"


def comparisons_dir() -> Path:
    return project_dir() / "comparisons"


def index_path() -> Path:
    return comparisons_dir() / "index.json"


def comparison_dir(cmp_id: str) -> Path:
    return comparisons_dir() / cmp_id


def cmp_id_for(earlier_run_id: str, later_run_id: str) -> str:
    return f"{earlier_run_id}__vs__{later_run_id}"


def load_index() -> list[dict[str, Any]]:
    path = index_path()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [x for x in data if isinstance(x, dict)]


def _write_index(entries: list[dict[str, Any]]) -> None:
    comparisons_dir().mkdir(parents=True, exist_ok=True)
    # Most recent first
    entries = sorted(entries, key=lambda e: str(e.get("created_at") or ""), reverse=True)
    index_path().write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def upsert_index(meta: dict[str, Any]) -> list[dict[str, Any]]:
    cid = str(meta.get("cmp_id") or "")
    entries = [e for e in load_index() if str(e.get("cmp_id") or "") != cid]
    entries.insert(0, {
        "cmp_id": cid,
        "earlier_run_id": meta.get("earlier_run_id"),
        "later_run_id": meta.get("later_run_id"),
        "earlier_scan_date": meta.get("earlier_scan_date"),
        "later_scan_date": meta.get("later_scan_date"),
        "status": meta.get("status") or "done",
        "created_at": meta.get("created_at"),
        "summary": (str(meta.get("summary") or ""))[:200],
    })
    _write_index(entries)
    return entries


def save_comparison(meta: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    cid = str(meta["cmp_id"])
    d = comparison_dir(cid)
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["created_at"] = datetime.now(timezone.utc).isoformat()
    meta["status"] = "done"
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    analysis = dict(analysis)
    analysis["cmp_id"] = cid
    analysis["earlier_run_id"] = meta.get("earlier_run_id")
    analysis["later_run_id"] = meta.get("later_run_id")
    analysis["earlier_scan_date"] = meta.get("earlier_scan_date")
    analysis["later_scan_date"] = meta.get("later_scan_date")
    analysis["created_at"] = meta["created_at"]
    (d / "change_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    meta["summary"] = analysis.get("summary") or ""
    upsert_index(meta)
    return analysis


def load_comparison(cmp_id: str) -> dict[str, Any] | None:
    path = comparison_dir(cmp_id) / "change_analysis.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_meta(cmp_id: str) -> dict[str, Any] | None:
    path = comparison_dir(cmp_id) / "meta.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def artifact_flags(cmp_id: str) -> dict[str, bool]:
    d = comparison_dir(cmp_id)
    return {
        "html_ready": (d / "change_analysis.html").is_file(),
        "pdf_ready": (d / "change_analysis.pdf").is_file(),
        "json_ready": (d / "change_analysis.json").is_file(),
    }
