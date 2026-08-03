"""Sample landmark RGB colors from SLAM keyframe observations + source video/images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from image_sources import frame_cache_path, is_video, prefetch_frame_paths


def infer_start_timestamp(run_dir: Path | None, frame_trajectory: Path | None = None) -> float:
    candidates = []
    if frame_trajectory and frame_trajectory.exists():
        candidates.append(frame_trajectory)
    if run_dir is not None:
        candidates.append(run_dir / "frame_trajectory.tum")
    for tum in candidates:
        for line in tum.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return float(line.split()[0])
    return 0.0


def slam_timestamp_to_source_index(ts: float, start_ts: float, frame_skip: int) -> int:
    frame_skip = max(1, int(frame_skip))
    slam_id = int(round(float(ts) - float(start_ts)))
    return max(0, slam_id) * frame_skip


def index_landmark_observations(keyframes: dict[str, Any]) -> dict[int, list[tuple[str, int, float]]]:
    out: dict[int, list[tuple[str, int, float]]] = {}
    for kf_id, kf in keyframes.items():
        ts = float(kf["ts"])
        for i, lm_id in enumerate(kf["lm_ids"]):
            if lm_id is None or int(lm_id) < 0:
                continue
            out.setdefault(int(lm_id), []).append((str(kf_id), int(i), ts))
    return out


def pick_observation(
    lm_id: int,
    lm: dict[str, Any],
    observations: dict[int, list[tuple[str, int, float]]],
) -> tuple[str, int, float] | None:
    obs_list = observations.get(lm_id)
    if not obs_list:
        return None
    ref = lm.get("ref_keyfrm", lm.get("1st_keyfrm"))
    if ref is not None:
        ref_s = str(ref)
        for kf_id, kpt_idx, ts in obs_list:
            if kf_id == ref_s:
                return kf_id, kpt_idx, ts
    return obs_list[0]


def _height_fallback_color(pos: np.ndarray) -> np.ndarray:
    z = float(pos[2])
    t = 0.5 + 0.5 * np.tanh(z * 0.15)
    return np.array([0.25 + 0.55 * t, 0.45 + 0.35 * (1.0 - t), 0.85 - 0.55 * t], dtype=np.float64)


def sample_landmark_colors(
    landmarks: dict[Any, dict[str, Any]],
    keyframes: dict[str, Any],
    image_source: Path,
    *,
    frame_skip: int = 1,
    start_timestamp: float | None = None,
    cache_dir: Path | None = None,
    progress: bool = True,
) -> np.ndarray:
    """Return Nx3 RGB colors in [0,1] aligned with landmarks.items() iteration order."""
    import cv2

    image_source = image_source.resolve()
    if cache_dir is None:
        cache_dir = image_source.parent / ".frame_cache" / image_source.stem
    start_ts = float(start_timestamp if start_timestamp is not None else 0.0)

    observations = index_landmark_observations(keyframes)
    items = list(landmarks.items())
    obs_plan: list[tuple[str, int, float] | None] = []
    source_indices: set[int] = set()

    for lm_id, lm in items:
        obs = pick_observation(int(lm_id), lm, observations)
        obs_plan.append(obs)
        if obs is not None:
            source_indices.add(slam_timestamp_to_source_index(obs[2], start_ts, frame_skip))

    if source_indices and (is_video(image_source) or image_source.is_dir()):
        prefetch_frame_paths(image_source, source_indices, cache_dir, progress=progress)

    frame_images: dict[int, np.ndarray] = {}
    colors = np.zeros((len(items), 3), dtype=np.float64)
    for idx, ((lm_id, lm), obs) in enumerate(zip(items, obs_plan)):
        pos = np.asarray(lm["pos_w"], dtype=np.float64).reshape(3)
        if obs is None:
            colors[idx] = _height_fallback_color(pos)
            continue

        kf_id, kpt_idx, ts = obs
        kf = keyframes[kf_id]
        pt = kf["undist_keypts"][kpt_idx]["pt"]
        src_idx = slam_timestamp_to_source_index(ts, start_ts, frame_skip)
        frame_path = frame_cache_path(image_source, src_idx, cache_dir)

        if not frame_path.exists():
            colors[idx] = _height_fallback_color(pos)
            continue

        img = frame_images.get(src_idx)
        if img is None:
            img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if img is None:
                colors[idx] = _height_fallback_color(pos)
                continue
            frame_images[src_idx] = img

        h, w = img.shape[:2]
        x = int(round(float(pt[0])))
        y = int(round(float(pt[1])))
        x = min(max(x, 0), w - 1)
        y = min(max(y, 0), h - 1)
        b, g, r = img[y, x]
        colors[idx] = np.array([r, g, b], dtype=np.float64) / 255.0

    if progress:
        uniq = len({tuple(np.round(c * 255).astype(int)) for c in colors})
        print(f"Landmark colors: {len(colors)} points, {uniq} unique RGB values")
    return colors
