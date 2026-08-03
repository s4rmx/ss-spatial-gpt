"""Default and environment-based paths for Kodifly VPA outputs."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "dataset" / "site_runs"

_ENV_KEYS = ("OUTPUT_ROOT", "KODIFLY_OUTPUT_DIR")


def output_root(explicit: Path | str | None = None) -> Path:
    """Root directory for SLAM runs, alignment artifacts, and final exports."""
    if explicit is not None:
        path = Path(explicit).expanduser()
    else:
        path = None
        for key in _ENV_KEYS:
            val = os.environ.get(key)
            if val:
                path = Path(val).expanduser()
                break
        if path is None:
            path = DEFAULT_OUTPUT_ROOT
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
