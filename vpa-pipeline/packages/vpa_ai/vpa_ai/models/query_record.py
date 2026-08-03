from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class QueryRecord(BaseModel):
    query_id: str
    pair_id: str
    run1_index: int
    question: str
    answer: str
    pose_xy: list[float] = Field(default_factory=list)
    walk_fraction: float = 0.0
    model: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
