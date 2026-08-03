"""JSON / JSONL persistence under output_root/ai/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def ensure_ai_dirs(output_root: Path) -> Path:
    ai = output_root / "ai"
    (ai / "pair_vqa").mkdir(parents=True, exist_ok=True)
    (ai / "pair_renders").mkdir(parents=True, exist_ok=True)
    (ai / "evidence").mkdir(parents=True, exist_ok=True)
    (ai / "visual_evidence").mkdir(parents=True, exist_ok=True)
    (ai / "agent_sessions").mkdir(parents=True, exist_ok=True)
    (ai / "queries").mkdir(parents=True, exist_ok=True)
    (ai / "tickets").mkdir(parents=True, exist_ok=True)
    return ai


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_model(path: Path, model: BaseModel) -> None:
    write_json(path, model.model_dump())


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
