"""
Window-aware EDM instance tracker.

Runs independently per temporal window, then performs a cross-window merge
pass so the same physical object gets a consistent ID across windows.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pipeline.edm.edm_matcher import (
    EDMMatcher,
    default_center_thresh,
    default_cert_thresh,
    default_iou_thresh,
    project_bbox,
)

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    category: str
    frame_name: str
    timestamp_s: float
    bbox_xyxy: list[int]
    confidence: float
    image_size: tuple[int, int]


@dataclass
class InstanceTrack:
    instance_id: str
    display_name: str
    category: str
    window_index: int = 0
    detections: list[RawDetection] = field(default_factory=list)
    best: Optional[RawDetection] = None
    frames_occupied: set[str] = field(default_factory=set)

    def to_public_dict(self) -> dict[str, Any]:
        best = self.best
        return {
            "instance_id": self.instance_id,
            "display_name": self.display_name,
            "category": self.category,
            "detection_count": len(self.detections),
            "best": None
            if best is None
            else {
                "frame": best.frame_name,
                "timestamp_s": best.timestamp_s,
                "bbox_xyxy": list(best.bbox_xyxy),
                "confidence": best.confidence,
                "image_size": {"width": best.image_size[0], "height": best.image_size[1]},
            },
            "frames": [
                {
                    "frame": d.frame_name,
                    "timestamp_s": d.timestamp_s,
                    "bbox_xyxy": list(d.bbox_xyxy),
                    "confidence": d.confidence,
                    "image_size": {"width": d.image_size[0], "height": d.image_size[1]},
                }
                for d in self.detections
            ],
        }


def _det_score(d: RawDetection) -> float:
    x1, y1, x2, y2 = d.bbox_xyxy
    area = max(0, x2 - x1) * max(0, y2 - y1)
    w, h = d.image_size
    area_frac = area / float(max(1, w * h))
    size_term = min(area_frac / 0.05, 1.0)
    return float(d.confidence) * (0.55 + 0.45 * size_term)


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def circular_dx(x1: float, x2: float, width: float) -> float:
    dx = x2 - x1
    if dx > width * 0.5:
        dx -= width
    elif dx < -width * 0.5:
        dx += width
    return dx


def center_dist_score(box_a, box_b, img_w: float, img_h: float) -> float:
    ax = 0.5 * (box_a[0] + box_a[2])
    ay = 0.5 * (box_a[1] + box_a[3])
    bx = 0.5 * (box_b[0] + box_b[2])
    by = 0.5 * (box_b[1] + box_b[3])
    dx = circular_dx(ax, bx, img_w)
    dy = by - ay
    dist = float(np.hypot(dx, dy))
    aw = max(1.0, box_a[2] - box_a[0])
    ah = max(1.0, box_a[3] - box_a[1])
    bw = max(1.0, box_b[2] - box_b[0])
    bh = max(1.0, box_b[3] - box_b[1])
    scale = 0.5 * (0.5 * (aw + bw) + 0.5 * (ah + bh))
    return float(np.exp(-0.5 * (dist / max(scale, 1.0)) ** 2))


def associate(
    prev_dets: list[dict[str, Any]],
    curr_dets: list[dict[str, Any]],
    warp_ab: np.ndarray,
    cert: np.ndarray,
    *,
    iou_thresh: float,
    cert_thresh: float,
    center_thresh: float,
) -> list[tuple[int, int]]:
    """Match prev -> curr detections. Returns (prev_idx, curr_idx) pairs (same category only)."""
    if not prev_dets or not curr_dets:
        return []

    n, m = len(prev_dets), len(curr_dets)
    cost = np.full((n, m), 1e6, dtype=np.float64)
    valid = np.zeros((n, m), dtype=bool)

    for i, pd in enumerate(prev_dets):
        src = pd.get("image_size") or {}
        src_w = int(src.get("width") or 0)
        src_h = int(src.get("height") or 0)
        dst = curr_dets[0].get("image_size") or {}
        dst_w = int(dst.get("width") or src_w)
        dst_h = int(dst.get("height") or src_h)
        if src_w <= 0 or src_h <= 0:
            continue
        proj, mean_c = project_bbox(
            warp_ab, cert, pd["bbox_xyxy"], src_w, src_h, dst_w, dst_h
        )
        if mean_c < cert_thresh:
            continue
        for j, cd in enumerate(curr_dets):
            if pd.get("category") != cd.get("category"):
                continue
            iou = bbox_iou(proj, cd["bbox_xyxy"])
            cscore = center_dist_score(proj, cd["bbox_xyxy"], dst_w, dst_h)
            score = max(iou, cscore)
            if iou < iou_thresh and cscore < center_thresh:
                continue
            cost[i, j] = 1.0 - score
            valid[i, j] = True

    pairs: list[tuple[int, int]] = []
    if linear_sum_assignment is not None and valid.any():
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if valid[i, j]:
                pairs.append((int(i), int(j)))
    else:
        flat = [
            (cost[i, j], i, j)
            for i in range(n)
            for j in range(m)
            if valid[i, j]
        ]
        flat.sort()
        used_i: set[int] = set()
        used_j: set[int] = set()
        for _, i, j in flat:
            if i in used_i or j in used_j:
                continue
            pairs.append((i, j))
            used_i.add(i)
            used_j.add(j)
    return pairs


def _format_display_name(category: str, n: int) -> str:
    """Human-readable display name from snake_case category + counter."""
    readable = category.replace("_", " ").title()
    return f"{readable} {n:03d}"


def _raw_to_dict(d: RawDetection) -> dict[str, Any]:
    return {
        "category": d.category,
        "frame": d.frame_name,
        "timestamp_s": d.timestamp_s,
        "bbox_xyxy": list(d.bbox_xyxy),
        "confidence": d.confidence,
        "image_size": {"width": d.image_size[0], "height": d.image_size[1]},
    }


def _dict_to_raw(d: dict[str, Any]) -> RawDetection:
    size = d.get("image_size") or {}
    return RawDetection(
        category=str(d["category"]),
        frame_name=str(d.get("frame") or d.get("frame_name") or ""),
        timestamp_s=float(d.get("timestamp_s") or 0.0),
        bbox_xyxy=[int(v) for v in d["bbox_xyxy"]],
        confidence=float(d.get("confidence") or 0.0),
        image_size=(int(size.get("width") or 0), int(size.get("height") or 0)),
    )


class WindowTracker:
    """
    Tracks instances within a single temporal window of consecutive frames.
    Frames within a window are sequential so EDM can safely link them.
    """

    def __init__(
        self,
        matcher: EDMMatcher,
        frame_paths: list[Path],
        frame_names: list[str],
        window_index: int,
        global_counters: dict[str, int],
        *,
        iou_thresh: float | None = None,
        cert_thresh: float | None = None,
        center_thresh: float | None = None,
    ):
        self.matcher = matcher
        self.frame_paths = list(frame_paths)
        self.frame_names = list(frame_names)
        self.n = len(frame_names)
        self.window_index = window_index
        self.counters = global_counters
        self.iou_thresh = default_iou_thresh() if iou_thresh is None else float(iou_thresh)
        self.cert_thresh = default_cert_thresh() if cert_thresh is None else float(cert_thresh)
        self.center_thresh = (
            default_center_thresh() if center_thresh is None else float(center_thresh)
        )
        self.ready: list[list[dict[str, Any]] | None] = [None] * self.n
        self.assigned: list[bool] = [False] * self.n
        self.tracks: dict[str, InstanceTrack] = {}
        self.frontier = 0

    def feed_frame(self, local_idx: int, detections: list[RawDetection]) -> None:
        if local_idx < 0 or local_idx >= self.n:
            return
        if self.ready[local_idx] is not None:
            return
        self.ready[local_idx] = [_raw_to_dict(d) for d in detections]

        if local_idx == 0 and not self.assigned[0]:
            self._assign_new_ids(0)
            self.assigned[0] = True

        while self.frontier < self.n - 1:
            i, j = self.frontier, self.frontier + 1
            if self.ready[i] is None or self.ready[j] is None:
                break
            if not self.assigned[i]:
                break
            if self.assigned[j]:
                self.frontier += 1
                continue
            self._link_pair(i, j)
            self.assigned[j] = True
            self.frontier += 1

    def flush(self) -> None:
        """Assign fresh IDs to any frames that never got linked."""
        for idx in range(self.n):
            if self.ready[idx] is None or self.assigned[idx]:
                continue
            self._assign_new_ids(idx)
            self.assigned[idx] = True

    def _assign_new_ids(self, frame_index: int) -> None:
        rows = self.ready[frame_index] or []
        for row in rows:
            iid, display = self._new_ids(str(row["category"]))
            row["instance_id"] = iid
            row["display_name"] = display
            self._ingest_row(row)

    def _link_pair(self, i: int, j: int) -> None:
        prev = self.ready[i] or []
        curr = self.ready[j] or []
        warp_ab, cert = self.matcher.match(self.frame_paths[i], self.frame_paths[j])
        pairs = associate(
            prev, curr, warp_ab, cert,
            iou_thresh=self.iou_thresh,
            cert_thresh=self.cert_thresh,
            center_thresh=self.center_thresh,
        )
        matched: set[int] = set()
        for pi, cj in pairs:
            iid = prev[pi].get("instance_id")
            display = prev[pi].get("display_name")
            if not iid:
                continue
            curr[cj]["instance_id"] = iid
            curr[cj]["display_name"] = display
            matched.add(cj)

        for cj, row in enumerate(curr):
            if cj not in matched:
                iid, display = self._new_ids(str(row["category"]))
                row["instance_id"] = iid
                row["display_name"] = display
            self._ingest_row(row)

        logger.info(
            "EDM window=%s link %s -> %s: linked=%s new=%s",
            self.window_index,
            self.frame_names[i],
            self.frame_names[j],
            len(pairs),
            len(curr) - len(matched),
        )

    def _new_ids(self, category: str) -> tuple[str, str]:
        self.counters[category] += 1
        n = self.counters[category]
        instance_id = f"{category}_{n:03d}"
        display = _format_display_name(category, n)
        return instance_id, display

    def _ingest_row(self, row: dict[str, Any]) -> None:
        iid = str(row.get("instance_id") or "")
        if not iid:
            return
        raw = _dict_to_raw(row)
        track = self.tracks.get(iid)
        if track is None:
            track = InstanceTrack(
                instance_id=iid,
                display_name=str(row.get("display_name") or iid),
                category=raw.category,
                window_index=self.window_index,
            )
            self.tracks[iid] = track
        track.detections.append(raw)
        track.frames_occupied.add(raw.frame_name)
        track.best = max(track.detections, key=_det_score)


class MultiWindowTracker:
    """
    Orchestrates multiple WindowTrackers and merges instance IDs across windows.

    Cross-window merge: for each pair of windows, compares the best-detection
    bboxes of same-category tracks by IoU on a shared coordinate space. Tracks
    that spatially overlap (IoU > merge_iou_thresh) are merged — the one with
    more detections keeps the ID.
    """

    def __init__(
        self,
        matcher: EDMMatcher,
        *,
        merge_iou_thresh: float = 0.3,
        iou_thresh: float | None = None,
        cert_thresh: float | None = None,
        center_thresh: float | None = None,
    ):
        self.matcher = matcher
        self.merge_iou_thresh = merge_iou_thresh
        self.iou_thresh = iou_thresh
        self.cert_thresh = cert_thresh
        self.center_thresh = center_thresh
        self._counters: dict[str, int] = defaultdict(int)
        self.windows: list[WindowTracker] = []

    def add_window(self, frame_paths: list[Path], frame_names: list[str]) -> WindowTracker:
        wt = WindowTracker(
            self.matcher, frame_paths, frame_names,
            window_index=len(self.windows),
            global_counters=self._counters,
            iou_thresh=self.iou_thresh,
            cert_thresh=self.cert_thresh,
            center_thresh=self.center_thresh,
        )
        self.windows.append(wt)
        return wt

    def flush_all(self) -> None:
        for w in self.windows:
            w.flush()

    def merged_instances_payload(self) -> dict[str, Any]:
        """Collect all tracks, merge cross-window duplicates, build payload."""
        all_tracks: dict[str, InstanceTrack] = {}
        for w in self.windows:
            all_tracks.update(w.tracks)

        merged = self._merge_cross_window(list(all_tracks.values()))
        merged.sort(key=lambda t: (t.category, t.instance_id))
        return _tracks_to_payload(merged)

    def _merge_cross_window(self, tracks: list[InstanceTrack]) -> list[InstanceTrack]:
        """
        Merge tracks from different windows that represent the same physical object.
        Uses best-detection bbox IoU as proxy for spatial overlap.
        """
        if len(tracks) <= 1:
            return tracks

        # Build (track_idx, category, bbox_xyxy) list for tracks with best detections
        indexed: list[tuple[int, str, list[int]]] = []
        for i, t in enumerate(tracks):
            if t.best and t.best.bbox_xyxy:
                indexed.append((i, t.category, list(t.best.bbox_xyxy)))

        # Union-find for merging
        parent = list(range(len(tracks)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            parent[find(a)] = find(b)

        for ii in range(len(indexed)):
            for jj in range(ii + 1, len(indexed)):
                ti, cat_i, box_i = indexed[ii]
                tj, cat_j, box_j = indexed[jj]
                if cat_i != cat_j:
                    continue
                if tracks[ti].window_index == tracks[tj].window_index:
                    continue
                if bbox_iou(box_i, box_j) >= self.merge_iou_thresh:
                    union(ti, tj)

        # Group by root; keep the track with the most detections as canonical
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(tracks)):
            groups[find(i)].append(i)

        merged: list[InstanceTrack] = []
        for root, members in groups.items():
            if len(members) == 1:
                merged.append(tracks[members[0]])
                continue
            # Canonical = highest detection_count
            canon_idx = max(members, key=lambda i: len(tracks[i].detections))
            canon = tracks[canon_idx]
            for i in members:
                if i == canon_idx:
                    continue
                other = tracks[i]
                canon.detections.extend(other.detections)
                canon.frames_occupied.update(other.frames_occupied)
            canon.best = max(canon.detections, key=_det_score)
            merged.append(canon)
            logger.info(
                "Cross-window merge: %s tracks → %s (category=%s)",
                len(members),
                canon.instance_id,
                canon.category,
            )

        return merged


def _tracks_to_payload(tracks: list[InstanceTrack]) -> dict[str, Any]:
    by_cat: dict[str, int] = defaultdict(int)
    for t in tracks:
        by_cat[t.category] += 1
    return {
        "totals": {
            "instances": len(tracks),
            "by_category": dict(by_cat),
        },
        "instances": [t.to_public_dict() for t in tracks],
    }
