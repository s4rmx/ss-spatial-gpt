"""Resolve frame paths from image directories or video files (MP4, etc.)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def is_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


def list_images(img_dir: Path) -> list[Path]:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise RuntimeError(f"No images found in {img_dir}")
    return imgs


def frame_count(source: Path) -> int:
    source = source.resolve()
    if source.is_dir():
        return len(list_images(source))
    if is_video(source):
        from bench_utils import probe_input

        meta = probe_input(source, frame_skip=1)
        n = int(meta.get("num_frames") or meta.get("num_images") or 0)
        if n <= 0:
            raise RuntimeError(f"Could not determine frame count for video: {source}")
        return n
    raise RuntimeError(f"Unsupported image source: {source}")


def frame_cache_path(source: Path, index: int, cache_dir: Path) -> Path:
    return cache_dir / f"{source.stem}_frame_{index:06d}.jpg"


def _frame_cached(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def prefetch_frame_paths(
    source: Path,
    indices: Iterable[int],
    cache_dir: Path,
    *,
    progress: bool = True,
) -> None:
    """Decode a video once and cache all requested frame indices."""
    source = source.resolve()
    if source.is_dir() or not is_video(source):
        return

    unique = sorted({int(i) for i in indices})
    missing = [
        i
        for i in unique
        if not _frame_cached(frame_cache_path(source, i, cache_dir))
    ]
    if not missing:
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = set(missing)
    max_index = max(missing)

    import cv2

    if progress:
        print(
            f"Prefetching {len(missing)} frames from {source.name} "
            f"(single decode pass, up to frame {max_index})..."
        )

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    frame_n = 0
    saved = 0
    try:
        while frame_n <= max_index and needed:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_n in needed:
                out = frame_cache_path(source, frame_n, cache_dir)
                if not _frame_cached(out):
                    cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                needed.discard(frame_n)
                saved += 1
                if progress and saved % 50 == 0:
                    print(f"  ... cached {saved}/{len(missing)} frames")
            frame_n += 1
    finally:
        cap.release()

    if needed:
        raise RuntimeError(
            f"Video ended at frame {frame_n - 1}; still missing indices "
            f"(first missing: {min(needed)})"
        )

    if progress:
        print(f"Cached {len(missing)} frames -> {cache_dir}")


def ensure_frame_path(source: Path, index: int, cache_dir: Path) -> Path:
    """Return on-disk path for frame `index` (0-based) from a directory or video."""
    source = source.resolve()
    if source.is_dir():
        images = list_images(source)
        if index < 0 or index >= len(images):
            raise IndexError(f"Frame index {index} out of range for {source} ({len(images)} frames)")
        return images[index]

    if not is_video(source):
        raise RuntimeError(f"Unsupported image source: {source}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    out = frame_cache_path(source, index, cache_dir)
    if _frame_cached(out):
        return out

    prefetch_frame_paths(source, [index], cache_dir, progress=False)
    if not _frame_cached(out):
        raise RuntimeError(f"Failed to extract frame {index} from {source}")
    return out
