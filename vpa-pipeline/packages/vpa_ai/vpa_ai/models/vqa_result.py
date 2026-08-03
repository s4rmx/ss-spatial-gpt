from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class BboxAnnotation(BaseModel):
    label: str
    scan: Literal["scan1", "scan2"]
    box: list[int]
    description: str = ""

    @field_validator("box")
    @classmethod
    def validate_box(cls, v: list[int]) -> list[int]:
        if len(v) != 4:
            raise ValueError("box must have 4 values [y1, x1, y2, x2]")
        return [max(0, min(1000, int(x))) for x in v]


class PairVqaResult(BaseModel):
    pair_id: str
    walk_fraction: float
    pose_xy: list[float]
    run1_image: str = ""
    run2_image: str = ""
    changes_summary: str
    materials_equipment: str = ""
    issues_observed: str = ""
    severity: int = Field(ge=1, le=5, default=3)
    categories: list[str] = Field(default_factory=list)
    location_description: str = ""
    ambiguity_note: str = ""
    numeric_evidence: str = ""
    match_confidence: float | None = None
    vpr_cosim: float | None = None
    pose_dist_units: float | None = None
    bboxes: list[BboxAnnotation] = Field(default_factory=list)
    raw_text: str = ""
    model: str = ""


class SiteReportResult(BaseModel):
    title: str = "Site Visual Progress Report"
    executive_summary: str = ""
    sampled_pairs: list[dict[str, Any]] = Field(default_factory=list)
    sections: list[dict[str, Any]] = Field(default_factory=list)
    cross_cutting_themes: list[str] = Field(default_factory=list)
    coverage_note: str = ""
    markdown: str = ""
    model: str = ""
    n_pairs_sampled: int = 0
    site_metadata: dict[str, Any] = Field(default_factory=dict)
    pipeline_stats: dict[str, Any] = Field(default_factory=dict)
