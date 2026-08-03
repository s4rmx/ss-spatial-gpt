#!/usr/bin/env python3
"""Benchmark helpers for end-to-end SLAM / alignment pipelines."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_image_size(path: Path) -> tuple[int, int] | None:
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        h, w = img.shape[:2]
        return int(w), int(h)
    except Exception:
        pass

    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            w, h = img.size
            return int(w), int(h)
    except Exception:
        return None


def _ffprobe_video(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,duration,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        out = subprocess.check_output(cmd, text=True)
        data = json.loads(out)
        stream = (data.get("streams") or [{}])[0]
        fps = 0.0
        rate = stream.get("r_frame_rate", "0/1")
        if isinstance(rate, str) and "/" in rate:
            num, den = rate.split("/", 1)
            if float(den) != 0:
                fps = float(num) / float(den)
        nb_frames = stream.get("nb_frames")
        duration = stream.get("duration")
        num_frames = int(nb_frames) if nb_frames not in (None, "N/A") else None
        if num_frames is None and duration and fps:
            num_frames = int(round(float(duration) * fps))
        return {
            "width": int(stream.get("width", 0) or 0),
            "height": int(stream.get("height", 0) or 0),
            "num_frames": num_frames,
            "duration_s": float(duration) if duration else None,
            "fps": fps,
        }
    except Exception:
        return {}


def probe_input(path: str | Path, frame_skip: int = 1) -> dict[str, Any]:
    p = Path(path)
    frame_skip = max(1, int(frame_skip))
    meta: dict[str, Any] = {
        "path": str(p.resolve()),
        "frame_skip": frame_skip,
    }

    if p.is_dir():
        images = sorted(x for x in p.iterdir() if x.suffix.lower() in IMAGE_EXTS)
        meta["kind"] = "images"
        meta["num_images"] = len(images)
        if images:
            size = _read_image_size(images[0])
            if size:
                meta["width"], meta["height"] = size
        meta["effective_frames"] = math.ceil(meta.get("num_images", 0) / frame_skip)
    elif p.is_file():
        meta["kind"] = "video"
        video = _ffprobe_video(p)
        meta.update(video)
        total = int(meta.get("num_frames") or 0)
        meta["num_images"] = total
        meta["effective_frames"] = math.ceil(total / frame_skip) if total else None
        if not meta.get("width") or not meta.get("height"):
            # Fall back to extracting one frame if ffprobe is incomplete.
            tmp = Path("/tmp/bench_probe_frame.jpg")
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(p), "-vframes", "1", str(tmp)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                size = _read_image_size(tmp)
                if size:
                    meta["width"], meta["height"] = size
            finally:
                tmp.unlink(missing_ok=True)
    else:
        meta["kind"] = "missing"

    w = int(meta.get("width") or 0)
    h = int(meta.get("height") or 0)
    meta["megapixels"] = round((w * h) / 1_000_000, 3) if w and h else None
    return meta


def _load(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def init_benchmark(
    json_path: str | Path,
    *,
    backend: str,
    source_name: str,
    target_name: str,
    source_input: str,
    target_input: str,
    frame_skip: int,
    output_dir: str | None = None,
) -> dict[str, Any]:
    path = Path(json_path)
    data = _load(path)
    data.update(
        {
            "backend": backend,
            "source_name": source_name,
            "target_name": target_name,
            "frame_skip": int(frame_skip),
            "output_dir": output_dir,
            "started_at": data.get("started_at") or _utc_now(),
            "updated_at": _utc_now(),
            "inputs": {
                "source": probe_input(source_input, frame_skip),
                "target": probe_input(target_input, frame_skip),
            },
            "stages": data.get("stages", {}),
        }
    )
    _save(path, data)
    return data


def record_stage(
    json_path: str | Path,
    stage: str,
    *,
    start_epoch: float | None = None,
    end_epoch: float | None = None,
    duration_s: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(json_path)
    data = _load(path)
    if duration_s is None:
        if start_epoch is None or end_epoch is None:
            raise ValueError("Provide duration_s or both start_epoch and end_epoch")
        duration_s = max(0.0, end_epoch - start_epoch)

    stage_info: dict[str, Any] = {
        "duration_s": round(duration_s, 3),
        "finished_at": _utc_now(),
    }
    if start_epoch is not None:
        stage_info["start_epoch"] = start_epoch
    if end_epoch is not None:
        stage_info["end_epoch"] = end_epoch
    if extra:
        stage_info.update(extra)

    stages = data.setdefault("stages", {})
    stages[stage] = stage_info
    data["updated_at"] = _utc_now()

    total = sum(float(v.get("duration_s", 0.0)) for v in stages.values())
    data["total_duration_s"] = round(total, 3)
    _save(path, data)
    return data


def record_run_input(
    json_path: str | Path,
    run_name: str,
    input_path: str,
    frame_skip: int,
) -> dict[str, Any]:
    path = Path(json_path)
    data = _load(path)
    runs = data.setdefault("run_inputs", {})
    runs[run_name] = probe_input(input_path, frame_skip)
    data["updated_at"] = _utc_now()
    _save(path, data)
    return data


def finalize_benchmark(json_path: str | Path, status: str = "completed") -> dict[str, Any]:
    path = Path(json_path)
    data = _load(path)
    data["status"] = status
    data["finished_at"] = _utc_now()
    data["updated_at"] = data["finished_at"]
    _save(path, data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--json", required=True)
    p_init.add_argument("--backend", required=True)
    p_init.add_argument("--source-name", required=True)
    p_init.add_argument("--target-name", required=True)
    p_init.add_argument("--source-input", required=True)
    p_init.add_argument("--target-input", required=True)
    p_init.add_argument("--frame-skip", type=int, default=1)
    p_init.add_argument("--output-dir")

    p_stage = sub.add_parser("record-stage")
    p_stage.add_argument("--json", required=True)
    p_stage.add_argument("--stage", required=True)
    p_stage.add_argument("--start", type=float)
    p_stage.add_argument("--end", type=float)
    p_stage.add_argument("--duration", type=float)
    p_stage.add_argument("--extra-json")

    p_run = sub.add_parser("record-run-input")
    p_run.add_argument("--json", required=True)
    p_run.add_argument("--run-name", required=True)
    p_run.add_argument("--input", required=True)
    p_run.add_argument("--frame-skip", type=int, default=1)

    p_probe = sub.add_parser("probe-input")
    p_probe.add_argument("input")
    p_probe.add_argument("--frame-skip", type=int, default=1)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--json", required=True)
    p_fin.add_argument("--status", default="completed")

    args = parser.parse_args()

    if args.cmd == "init":
        init_benchmark(
            args.json,
            backend=args.backend,
            source_name=args.source_name,
            target_name=args.target_name,
            source_input=args.source_input,
            target_input=args.target_input,
            frame_skip=args.frame_skip,
            output_dir=args.output_dir,
        )
    elif args.cmd == "record-stage":
        extra = json.loads(args.extra_json) if args.extra_json else None
        record_stage(
            args.json,
            args.stage,
            start_epoch=args.start,
            end_epoch=args.end,
            duration_s=args.duration,
            extra=extra,
        )
    elif args.cmd == "record-run-input":
        record_run_input(args.json, args.run_name, args.input, args.frame_skip)
    elif args.cmd == "probe-input":
        print(json.dumps(probe_input(args.input, args.frame_skip), indent=2))
    elif args.cmd == "finalize":
        finalize_benchmark(args.json, status=args.status)


if __name__ == "__main__":
    main()
