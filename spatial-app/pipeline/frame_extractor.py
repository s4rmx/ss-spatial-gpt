"""ffmpeg-based keyframe extraction from 360° video or image directories."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

ProgressCb = Callable[[str, int, str], None]

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class FrameInfo:
    index: int
    path: Path
    name: str
    timestamp_s: float


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def probe_duration_seconds(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip() or result.stdout}")
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not parse duration from ffprobe: {result.stdout!r}") from exc


def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    *,
    stride_seconds: float | None = None,
    max_side: int | None = None,
    jpeg_quality: int | None = None,
    progress_cb: ProgressCb | None = None,
) -> list[FrameInfo]:
    """Extract one JPEG keyframe every stride_seconds from a video."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found on PATH")

    stride = float(stride_seconds if stride_seconds is not None else _env_float("FRAME_STRIDE_SECONDS", 3.0))
    side = int(max_side if max_side is not None else _env_int("FRAME_MAX_SIDE", 1920))
    quality = int(jpeg_quality if jpeg_quality is not None else _env_int("FRAME_JPEG_QUALITY", 85))
    qscale = max(2, min(31, int(round(31 - (quality / 100.0) * 29))))

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink(missing_ok=True)

    if progress_cb:
        progress_cb("extract_frames", 5, f"Extracting keyframes every {stride}s")

    duration = probe_duration_seconds(video_path)
    pattern = str(out_dir / "frame_%05d.jpg")
    vf = f"fps=1/{stride},scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path), "-vf", vf, "-q:v", str(qscale), pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg extract failed: {result.stderr.strip() or result.stdout}")

    paths = sorted(out_dir.glob("frame_*.jpg"))
    if not paths:
        raise RuntimeError(f"No frames extracted from {video_path}")

    frames: list[FrameInfo] = []
    for i, path in enumerate(paths):
        m = re.search(r"frame_(\d+)", path.stem)
        file_idx = int(m.group(1)) if m else i
        ts = float(i) * stride
        frames.append(FrameInfo(index=file_idx, path=path, name=path.name, timestamp_s=round(ts, 3)))

    timestamp_map: dict[str, Any] = {
        "video": str(video_path),
        "stride_seconds": stride,
        "max_side": side,
        "duration_seconds": duration,
        "frame_count": len(frames),
        "frames": {f.name: {"index": f.index, "timestamp_s": f.timestamp_s} for f in frames},
    }
    map_path = out_dir / "timestamp_map.json"
    map_path.write_text(json.dumps(timestamp_map, indent=2) + "\n", encoding="utf-8")
    logger.info("Extracted %s frames → %s", len(frames), out_dir)
    if progress_cb:
        progress_cb("extract_frames", 15, f"Extracted {len(frames)} frames")
    return frames


def load_existing_frames(frames_dir: Path, *, expected_stride: float | None = None) -> list[FrameInfo] | None:
    """Return FrameInfo list if frames + timestamp_map.json exist and match stride."""
    map_path = frames_dir / "timestamp_map.json"
    if not map_path.exists() or not frames_dir.is_dir():
        return None
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if expected_stride is not None:
        stored = float(data.get("stride_seconds") or -1)
        if abs(stored - float(expected_stride)) > 1e-6:
            return None
    paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not paths:
        return None
    frame_meta = data.get("frames") or {}
    frames: list[FrameInfo] = []
    for i, path in enumerate(paths):
        rec = frame_meta.get(path.name) if isinstance(frame_meta, dict) else None
        if isinstance(rec, dict):
            idx = int(rec.get("index", i))
            ts = float(rec.get("timestamp_s", i * float(data.get("stride_seconds") or 1)))
        else:
            m = re.search(r"frame_(\d+)", path.stem)
            idx = int(m.group(1)) if m else i
            ts = float(i) * float(data.get("stride_seconds") or 1)
        frames.append(FrameInfo(index=idx, path=path, name=path.name, timestamp_s=round(ts, 3)))
    logger.info("Reusing %s cached frames from %s", len(frames), frames_dir)
    return frames


def load_or_extract_keyframes(
    video_path: Path,
    out_dir: Path,
    *,
    stride_seconds: float | None = None,
    force: bool | None = None,
    max_side: int | None = None,
    jpeg_quality: int | None = None,
    progress_cb: ProgressCb | None = None,
) -> tuple[list[FrameInfo], bool]:
    """Load cached frames when possible; otherwise extract. Returns (frames, reused)."""
    stride = float(stride_seconds if stride_seconds is not None else _env_float("FRAME_STRIDE_SECONDS", 3.0))
    do_force = bool(force) if force is not None else (
        (os.getenv("FORCE_FRAME_EXTRACT") or "").strip().lower() in {"1", "true", "yes", "on"}
    )
    if not do_force:
        cached = load_existing_frames(out_dir, expected_stride=stride)
        if cached:
            if progress_cb:
                progress_cb("extract_frames", 15, f"Reusing {len(cached)} cached frames")
            return cached, True
    frames = extract_keyframes(video_path, out_dir, stride_seconds=stride, max_side=max_side,
                                jpeg_quality=jpeg_quality, progress_cb=progress_cb)
    return frames, False


def load_frames_from_directory(
    frames_dir: Path,
    *,
    selected_names: list[str] | None = None,
    timestamp_stride: float = 0.0,
) -> list[FrameInfo]:
    """Build FrameInfo rows from a directory of panorama images."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    selected_set = {Path(n).name.lower() for n in (selected_names or []) if str(n).strip()}
    paths = sorted(
        p for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
        and (not selected_set or p.name.lower() in selected_set)
    )
    if not paths:
        raise RuntimeError(f"No panorama images found under {frames_dir}")

    timestamp_map_path = frames_dir / "timestamp_map.json"
    frame_meta: dict[str, Any] = {}
    if timestamp_map_path.exists():
        try:
            data = json.loads(timestamp_map_path.read_text(encoding="utf-8"))
            frame_meta = data.get("frames") if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            frame_meta = {}

    frames: list[FrameInfo] = []
    for i, path in enumerate(paths):
        rec = frame_meta.get(path.name) if isinstance(frame_meta, dict) else None
        if isinstance(rec, dict):
            idx = int(rec.get("index", i))
            ts = float(rec.get("timestamp_s", i * timestamp_stride))
        else:
            idx = i
            ts = float(i) * float(timestamp_stride or 0.0)
        frames.append(FrameInfo(index=idx, path=path, name=path.name, timestamp_s=round(ts, 3)))

    timestamp_map_path.write_text(
        json.dumps(
            {"source": "360_images",
             "frames": {f.name: {"index": f.index, "timestamp_s": f.timestamp_s} for f in frames}},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    logger.info("Loaded %s frames from directory %s", len(frames), frames_dir)
    return frames


def frames_to_dicts(frames: list[FrameInfo]) -> list[dict[str, Any]]:
    return [{**asdict(f), "path": str(f.path)} for f in frames]
