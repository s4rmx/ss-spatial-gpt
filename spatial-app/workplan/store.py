"""Workplan persistence + CSV parsing (project-level, not per-run)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def work_dir() -> Path:
    return Path(os.getenv("WORK_DIR", "outputs"))


def project_dir() -> Path:
    return work_dir() / "_project"


def workplan_path() -> Path:
    return project_dir() / "workplan.json"


def progress_dir() -> Path:
    return project_dir() / "progress"


def progress_path(run_id: str) -> Path:
    return progress_dir() / f"{run_id}.json"


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return s or "milestone"


def empty_workplan() -> dict[str, Any]:
    return {
        "version": 1,
        "source_filename": None,
        "updated_at": None,
        "expanded_at": None,
        "milestones": [],
    }


def load_workplan() -> dict[str, Any]:
    path = workplan_path()
    if not path.is_file():
        return empty_workplan()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_workplan()
    if not isinstance(data, dict):
        return empty_workplan()
    data.setdefault("version", 1)
    data.setdefault("milestones", [])
    return data


def save_workplan(plan: dict[str, Any]) -> dict[str, Any]:
    project_dir().mkdir(parents=True, exist_ok=True)
    plan = dict(plan)
    plan["version"] = int(plan.get("version") or 1)
    plan["updated_at"] = datetime.now(timezone.utc).isoformat()
    plan.setdefault("milestones", [])
    workplan_path().write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def load_progress(run_id: str) -> dict[str, Any] | None:
    path = progress_path(run_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_progress(run_id: str, assessment: dict[str, Any]) -> dict[str, Any]:
    progress_dir().mkdir(parents=True, exist_ok=True)
    assessment = dict(assessment)
    assessment["run_id"] = run_id
    assessment["assessed_at"] = datetime.now(timezone.utc).isoformat()
    progress_path(run_id).write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return assessment


def _cell(row: dict[str, str], *keys: str) -> str:
    for k in keys:
        if k in row and str(row[k]).strip():
            return str(row[k]).strip()
        # case-insensitive
        for rk, rv in row.items():
            if rk.strip().lower() == k.lower() and str(rv).strip():
                return str(rv).strip()
    return ""


def _int_or_none(val: str) -> int | None:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def make_milestone(
    *,
    name: str,
    start_date: str = "",
    end_date: str = "",
    start_week: int | None = None,
    end_week: int | None = None,
    duration_weeks: int | None = None,
    description: str = "",
    check_criteria: list[str] | None = None,
    expected_signals: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"ms_{_slug(name)}",
        "name": name,
        "start_date": start_date or None,
        "end_date": end_date or None,
        "start_week": start_week,
        "end_week": end_week,
        "duration_weeks": duration_weeks,
        "description": description or "",
        "check_criteria": list(check_criteria or []),
        "expected_signals": list(expected_signals or []),
        "manual_status": None,
        "manual_progress_pct": None,
    }


def parse_csv(text: str, *, source_filename: str | None = None) -> dict[str, Any]:
    """Parse schedule CSV into a workplan. Merges prior descriptions by name if present."""
    prior = {m.get("name", "").strip().lower(): m for m in load_workplan().get("milestones") or []}
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header row")

    milestones: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in reader:
        if not row:
            continue
        name = _cell(row, "Task", "task", "Milestone", "Name", "Activity")
        if not name:
            continue
        start_week = _int_or_none(_cell(row, "Start Week", "start_week"))
        end_week = _int_or_none(_cell(row, "End Week", "end_week"))
        duration = _int_or_none(_cell(row, "Duration (weeks)", "Duration", "duration_weeks"))
        start_date = _cell(row, "Start Date", "start_date")
        end_date = _cell(row, "End Date", "end_date")

        ms = make_milestone(
            name=name,
            start_date=start_date,
            end_date=end_date,
            start_week=start_week,
            end_week=end_week,
            duration_weeks=duration,
        )
        # Keep unique ids if duplicate task names
        base_id = ms["id"]
        n = 2
        while ms["id"] in seen_ids:
            ms["id"] = f"{base_id}_{n}"
            n += 1
        seen_ids.add(ms["id"])

        prev = prior.get(name.lower())
        if prev:
            ms["description"] = str(prev.get("description") or "")
            ms["check_criteria"] = list(prev.get("check_criteria") or [])
            ms["expected_signals"] = list(prev.get("expected_signals") or [])
            ms["manual_status"] = prev.get("manual_status")
            ms["manual_progress_pct"] = prev.get("manual_progress_pct")

        milestones.append(ms)

    if not milestones:
        raise ValueError("No milestones found in CSV (expected a Task column)")

    return {
        "version": 1,
        "source_filename": source_filename,
        "updated_at": None,
        "expanded_at": None,
        "milestones": milestones,
    }
