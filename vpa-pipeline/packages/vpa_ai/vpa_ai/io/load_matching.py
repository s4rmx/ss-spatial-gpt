"""Load matching outputs and Stella bundle from the site pipeline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from vpa_ai.config import Settings


def _ensure_site_utils(site_root: Path) -> None:
    """Add matching utils search paths (vpa-pipeline or legacy two_scan_site)."""
    pkg_root = Path(__file__).resolve().parents[3]  # packages/
    candidates: list[Path | None] = [
        Path(os.environ["VPA_MATCHING_UTILS"]) if os.environ.get("VPA_MATCHING_UTILS") else None,
        pkg_root / "matching",
        pkg_root.parent / "two_scan_site",
        site_root.resolve(),
    ]
    for root in candidates:
        if root is None:
            continue
        root = root.resolve()
        if not root.exists():
            continue
        # packages/matching/pipeline_utils_site.py (flat)
        if (root / "pipeline_utils_site.py").exists():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return
        # packages/matching/matching/pipeline_utils_site.py
        nested_dir = root / "matching"
        if (nested_dir / "pipeline_utils_site.py").exists():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return


def resolve_stella_export(settings: Settings) -> Path:
    if settings.stella_export and settings.stella_export.exists():
        return settings.stella_export
    candidates = [
        settings.output_root / "stella" / "scan1_final",
        settings.site_root / "stella" / "scan1_final",
        settings.site_root / "outputs-no-dtw" / "stella" / "scan1_final",
        settings.site_root / "outputs" / "stella" / "scan1_final",
        settings.site_root / "vslam" / "dataset" / "site_runs" / "scan1_final",
    ]
    for p in candidates:
        if (p / "manifest.json").exists():
            return p.resolve()
    raise FileNotFoundError(
        "No Stella export found. Set STELLA_EXPORT or run Zone A (stella worker)."
    )


def load_bundle(settings: Settings) -> dict[str, Any]:
    _ensure_site_utils(settings.site_root)
    from pipeline_utils_site import load_stella_bundle

    export_dir = resolve_stella_export(settings)
    return load_stella_bundle(export_dir)


def load_aligned_pairs(settings: Settings) -> list[dict[str, Any]]:
    path = settings.output_root / "step3_aligned_pairs.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing matched pairs: {path}. Run Zone B matching first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
