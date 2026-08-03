"""
Phase 1→2 Bridge — Temporal Window Builder.

SigLIP retrieval returns top-K frames in relevance order. This module:
1. Sorts retrieved frames by their sequence number (parsed from filename).
2. Groups consecutive indices into temporal windows (gap ≤ WINDOW_GAP_THRESHOLD).
3. Expands each window by ±EDM_WINDOW_EXPANSION frames from the full extracted set
   so EDM has sequential context.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class WindowGroup:
    """A group of sequential frames suitable for EDM tracking."""
    window_index: int
    frame_paths: list[Path]
    frame_names: list[str]
    frame_indices: list[int]   # original sequence indices
    retrieved_indices: set[int] = field(default_factory=set)  # which indices were actually retrieved
    retrieval_scores: dict[int, float] = field(default_factory=dict)


def _parse_seq_index(filename: str) -> int:
    """Extract sequence number from filenames like frame_00042.jpg → 42."""
    m = re.search(r"(\d+)", Path(filename).stem)
    return int(m.group(1)) if m else 0


def build_windows(
    retrieved_hits: list[Any],
    all_frames: list[Any],
    *,
    gap_threshold: int | None = None,
    expansion: int | None = None,
) -> list[WindowGroup]:
    """
    Convert SigLIP retrieval hits into temporal windows of sequential frames.

    Args:
        retrieved_hits: list of RetrievalHit (must have .frame_name and .score)
        all_frames: complete list of FrameInfo from frame_extractor (sorted by index)
        gap_threshold: max gap between consecutive indices to keep in one window
        expansion: how many extra frames to pad on each side of each window

    Returns:
        list of WindowGroup sorted by first frame index
    """
    gap_thresh = gap_threshold if gap_threshold is not None else int(
        os.getenv("WINDOW_GAP_THRESHOLD", "5")
    )
    expand = expansion if expansion is not None else int(
        os.getenv("EDM_WINDOW_EXPANSION", "2")
    )

    if not retrieved_hits:
        logger.warning("No retrieved hits; returning empty window list")
        return []

    # Build lookup: frame_name → FrameInfo
    frame_by_name: dict[str, Any] = {f.name: f for f in all_frames}
    all_sorted = sorted(all_frames, key=lambda f: f.index)
    index_to_frame: dict[int, Any] = {f.index: f for f in all_sorted}

    # Score mapping from retrieval
    score_by_name = {h.frame_name: h.score for h in retrieved_hits}

    # Sort hits by sequence index
    hits_sorted = sorted(
        retrieved_hits,
        key=lambda h: frame_by_name[h.frame_name].index if h.frame_name in frame_by_name else _parse_seq_index(h.frame_name)
    )

    # Group into windows by gap
    raw_groups: list[list[int]] = []
    current: list[int] = []
    for hit in hits_sorted:
        fi = frame_by_name[hit.frame_name].index if hit.frame_name in frame_by_name else _parse_seq_index(hit.frame_name)
        if not current or (fi - current[-1]) <= gap_thresh:
            current.append(fi)
        else:
            raw_groups.append(current)
            current = [fi]
    if current:
        raw_groups.append(current)

    all_indices = sorted(index_to_frame.keys())

    windows: list[WindowGroup] = []
    for wi, group_indices in enumerate(raw_groups):
        min_idx = min(group_indices)
        max_idx = max(group_indices)

        # Expand window by ±expansion frames
        expanded_min = max(all_indices[0], min_idx - expand)
        expanded_max = min(all_indices[-1], max_idx + expand)

        # Collect all frames in the expanded range
        window_frames = [
            index_to_frame[i]
            for i in range(expanded_min, expanded_max + 1)
            if i in index_to_frame
        ]
        window_frames.sort(key=lambda f: f.index)

        retrieved_set = set(group_indices)
        scores = {
            fi: score_by_name.get(index_to_frame[fi].name if fi in index_to_frame else "", 0.0)
            for fi in group_indices
        }

        windows.append(WindowGroup(
            window_index=wi,
            frame_paths=[f.path for f in window_frames],
            frame_names=[f.name for f in window_frames],
            frame_indices=[f.index for f in window_frames],
            retrieved_indices=retrieved_set,
            retrieval_scores=scores,
        ))
        logger.info(
            "Window %d: retrieved=%d frames, expanded=[%d..%d] → %d frames",
            wi, len(group_indices), expanded_min, expanded_max, len(window_frames),
        )

    logger.info(
        "Window builder: %d retrieved hits → %d windows, %d total frames to process",
        len(retrieved_hits), len(windows), sum(len(w.frame_paths) for w in windows),
    )
    return windows
