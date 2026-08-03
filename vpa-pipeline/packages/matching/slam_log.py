"""Parse Stella SLAM log files for tracked frame IDs."""

from __future__ import annotations

import re
from pathlib import Path

_DUMP_RE = re.compile(
    r'dump frame trajectory in "TUM" format from frame (\d+) to frame (\d+)'
    r'(?: \((\d+) frames\))?'
)
_SKIPPED_RE = re.compile(
    r"frame(?:\(s\))? from (\d+) to (\d+) (?:was/were|was|were) skipped",
    re.IGNORECASE,
)


def parse_frame_range_and_lost(log_path: Path) -> tuple[int, int, set[int]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    m = _DUMP_RE.search(text)
    if not m:
        raise RuntimeError(f"Could not parse trajectory frame range from {log_path}")
    start = int(m.group(1))
    end = int(m.group(2))
    lost = {int(x) for x in re.findall(r"frame (\d+) was lost", text)}
    for a, b in _SKIPPED_RE.findall(text):
        lost.update(range(int(a), int(b) + 1))
    return start, end, lost


def tracked_frame_ids(log_path: Path) -> list[int]:
    start, end, lost = parse_frame_range_and_lost(log_path)
    return [i for i in range(start, end + 1) if i not in lost]


def expected_tracked_count(log_path: Path) -> int | None:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    m = _DUMP_RE.search(text)
    if not m or m.group(3) is None:
        return None
    return int(m.group(3))
