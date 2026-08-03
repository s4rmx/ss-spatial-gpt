from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class MatchedPairWithTrajectory(BaseModel):
    pair_id: str
    run1_index: int
    run2_index: int
    run1_source_index: int | None = None
    run2_source_index: int | None = None
    run1_slam_frame: int | None = None
    run2_slam_frame: int | None = None
    vpr_cosim: float = 0.0
    combined: float = 0.0
    pose_dist_units: float | None = None
    pose_ratio: float | None = None
    pose_run1_xyz: list[float]
    pose_run2_xyz: list[float]
    pose_station_xyz: list[float]
    pose_xy: list[float]
    walk_fraction: float
    path_distance_run1: float
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _ensure_station(cls, data: Any) -> Any:
        if isinstance(data, dict) and "pose_station_xyz" not in data:
            p1 = data.get("pose_run1_xyz")
            p2 = data.get("pose_run2_xyz")
            if p1 and p2:
                data["pose_station_xyz"] = [(a + b) * 0.5 for a, b in zip(p1, p2, strict=True)]
        return data

    def image_paths(self, bundle: dict[str, Any]) -> tuple[Any, Any]:
        i, j = self.run1_index, self.run2_index
        return bundle["image_paths1"][i], bundle["image_paths2"][j]
