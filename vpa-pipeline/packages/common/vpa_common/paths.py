"""run_id-scoped layout (flat under run_dir, compatible with outputs-no-dtw)."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

StageName = Literal["prepare", "stella", "matching", "enrich", "site_report"]
StageState = Literal["pending", "running", "succeeded", "failed", "skipped"]


@dataclass
class RunPaths:
    """Canonical paths for one pipeline run.

    Layout mirrors two_scan_site/outputs-no-dtw so Zone C tools stay unchanged:
      run_dir/
        inputs/
        stella/scan1_final/
        step3_aligned_pairs.json
        figures/
        ai/
        logs/          # process.log + process.jsonl (timing)
        status.json
    """

    run_id: str
    run_dir: Path

    @classmethod
    def from_data_root(cls, data_root: Path, run_id: str) -> RunPaths:
        return cls(run_id=run_id, run_dir=(data_root / "runs" / run_id).resolve())

    @classmethod
    def from_run_dir(cls, run_dir: Path) -> RunPaths:
        run_dir = run_dir.resolve()
        return cls(run_id=run_dir.name, run_dir=run_dir)

    @property
    def inputs(self) -> Path:
        return self.run_dir / "inputs"

    @property
    def stella(self) -> Path:
        return self.run_dir / "stella"

    @property
    def stella_export(self) -> Path:
        return self.stella / "scan1_final"

    @property
    def figures(self) -> Path:
        return self.run_dir / "figures"

    @property
    def ai(self) -> Path:
        return self.run_dir / "ai"

    @property
    def logs(self) -> Path:
        return self.run_dir / "logs"

    @property
    def status_path(self) -> Path:
        return self.run_dir / "status.json"

    @property
    def pairs_json(self) -> Path:
        return self.run_dir / "step3_aligned_pairs.json"

    @property
    def pairs_enriched_json(self) -> Path:
        return self.run_dir / "step3_aligned_pairs_enriched.json"

    @property
    def pipeline_summary(self) -> Path:
        return self.run_dir / "pipeline_summary.json"

    def scan_video(self, which: Literal[1, 2]) -> Path:
        """Prefer scan{n}.mp4 then .MP4."""
        for ext in (".mp4", ".MP4", ".mov", ".MOV"):
            candidate = self.inputs / f"scan{which}{ext}"
            if candidate.exists():
                return candidate
        return self.inputs / f"scan{which}.mp4"

    def meta_path(self) -> Path:
        return self.inputs / "meta.json"

    def ensure_dirs(self) -> None:
        for p in (self.inputs, self.stella, self.figures, self.ai, self.logs):
            p.mkdir(parents=True, exist_ok=True)

    def load_meta(self) -> dict[str, Any]:
        path = self.meta_path()
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class RunStatus:
    run_id: str
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: Path) -> RunStatus:
        if not path.exists():
            return cls(run_id=path.parent.name, stages={}, updated_at="")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            run_id=data.get("run_id", path.parent.name),
            stages=data.get("stages", {}),
            updated_at=data.get("updated_at", ""),
        )

    def save(self, path: Path) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def update_stage_status(
    paths: RunPaths,
    stage: StageName,
    state: StageState,
    *,
    message: str = "",
    extra: dict[str, Any] | None = None,
) -> RunStatus:
    status = RunStatus.load(paths.status_path)
    status.run_id = paths.run_id
    entry: dict[str, Any] = {
        "state": state,
        "message": message,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        entry.update(extra)
    status.stages[stage] = entry
    status.save(paths.status_path)
    return status


def prepare_run(
    *,
    data_root: Path,
    run_id: str,
    incoming_dir: Path | None = None,
    copy_videos: bool = True,
) -> RunPaths:
    """Create run_dir and optionally ingest videos + meta from incoming/.

    Incoming layout:
      data/incoming/{run_id}/scan1.mp4, scan2.mp4, meta.json
    """
    paths = RunPaths.from_data_root(data_root, run_id)
    paths.ensure_dirs()

    src = (incoming_dir or (data_root / "incoming" / run_id)).resolve()
    if src.is_dir():
        for which in (1, 2):
            found = None
            for ext in (".mp4", ".MP4", ".mov", ".MOV"):
                candidate = src / f"scan{which}{ext}"
                if candidate.exists():
                    found = candidate
                    break
            if found is None:
                continue
            dest = paths.inputs / found.name
            if copy_videos:
                if not dest.exists() or dest.resolve() != found.resolve():
                    shutil.copy2(found, dest)
            else:
                if not dest.exists():
                    dest.symlink_to(found.resolve())

        meta_src = src / "meta.json"
        if meta_src.exists():
            shutil.copy2(meta_src, paths.meta_path())

    if not paths.meta_path().exists():
        # Only fields consumed by the pipeline from meta.json:
        # run_id (identity) + frame_skip (Zone A Stella). Zone C knobs live in .env.
        default_meta = {
            "run_id": run_id,
            "frame_skip": 15,
        }
        paths.meta_path().write_text(json.dumps(default_meta, indent=2) + "\n", encoding="utf-8")

    update_stage_status(paths, "prepare", "succeeded", message="run directory ready")
    return paths
