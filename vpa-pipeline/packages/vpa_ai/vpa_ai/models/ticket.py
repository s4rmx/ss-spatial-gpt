from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class Ticket(BaseModel):
    ticket_id: str
    query_id: str | None = None
    pair_id: str
    question: str = ""
    answer: str
    pose_xy: list[float] = Field(default_factory=list)
    walk_fraction: float = 0.0
    severity: int = Field(ge=1, le=5, default=3)
    status: str = "open"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
