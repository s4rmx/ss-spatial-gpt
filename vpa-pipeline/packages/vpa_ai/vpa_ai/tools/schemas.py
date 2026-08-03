"""Pydantic schemas for deterministic VPA agent tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from vpa_ai.models.vqa_result import BboxAnnotation, PairVqaResult


class ToolResult(BaseModel):
    tool: str
    status: Literal["ok", "error", "refused"] = "ok"
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class MaskAsset(BaseModel):
    scan: str
    index: int
    label: str
    mask_path: str
    overlay_path: str | None = None


class VisualEvidenceResult(BaseModel):
    pair_id: str
    source: Literal["cache", "generated"] = "cache"
    scan1_image: str
    scan2_image: str
    scan1_annotated: str
    scan2_annotated: str
    bboxes: list[BboxAnnotation] = Field(default_factory=list)
    masks: list[MaskAsset] = Field(default_factory=list)
    vqa: PairVqaResult | None = None

    def to_tool_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "source": self.source,
            "scan1_image": self.scan1_image,
            "scan2_image": self.scan2_image,
            "scan1_annotated": self.scan1_annotated,
            "scan2_annotated": self.scan2_annotated,
            "bboxes": [b.model_dump() for b in self.bboxes],
            "masks": [m.model_dump() for m in self.masks],
            "semantic": self.vqa.model_dump(exclude={"raw_text"}) if self.vqa else {},
        }


class SiteReportToolResult(BaseModel):
    n_pairs_sampled: int
    markdown_path: str
    html_path: str
    manifest_path: str
    pair_ids: list[str]

    def to_tool_dict(self) -> dict[str, Any]:
        return self.model_dump()


class PairQueryToolResult(BaseModel):
    query_id: str
    pair_id: str
    question: str
    answer: str

    def to_tool_dict(self) -> dict[str, Any]:
        return self.model_dump()
