"""
Docker-wrapped StellaVSLAM runner for single-scan camera trajectory extraction.

Mirrors vpa-pipeline's `run_and_export_slam.sh` invocation of
`stella_vslam-iridescence` (`run_video_slam` / `run_image_slam` + host-mounted
ORB vocab).

Prefer the original video when available: sparse analysis keyframes (e.g. every
2s) usually break monocular init/tracking. Poses are then mapped onto analysis
frame names via ``timestamp_map.json``.

If Stella/Docker is unavailable, falls back to a synthetic linear trajectory.
Synthetic caches are not reused when Docker + the Stella image are available.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CAMERA_1920 = _REPO_ROOT / "configs" / "equirectangular_1920.yaml"
_DEFAULT_CAMERA_3840 = _REPO_ROOT / "configs" / "equirectangular_3840.yaml"
_DEFAULT_VOCAB_CANDIDATES = (
    _REPO_ROOT / "vslam" / "vocab",
    Path(__file__).resolve().parents[2] / "vpa-pipeline" / "vslam" / "vocab",
)
_DEFAULT_PIPELINE_CANDIDATES = (
    _REPO_ROOT / "vslam" / "kodifly" / "pipeline",
    Path(__file__).resolve().parents[2] / "vpa-pipeline" / "vslam" / "kodifly" / "pipeline",
)
_GEOMETRY_ARTIFACT_NAMES = (
    "pointcloud.ply",
    "pointcloud.pcd",
    "camera_poses.ply",
    "camera_frames_spheres.ply",
    "camera_keyframes_spheres.ply",
    "landmarks.ply",
    "landmarks.pcd",
    "keyframes.ply",
    "keyframes.tum",
    "frame_trajectory.tum",
    "keyframe_trajectory.tum",
    "map.msg",
)


def run_stella(
    frames_dir: Path,
    output_dir: Path,
    *,
    video_path: Path | None = None,
    docker_image: str | None = None,
    frame_skip: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """
    Run StellaVSLAM and return poses keyed by analysis frame names.

    Returns ``{"source": "stella_vslam"|"synthetic_linear", "poses": {...}}``.
    """
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "trajectory.json"
    image = docker_image or os.getenv("STELLA_DOCKER_IMAGE", "stella_vslam-iridescence:latest")

    docker_available = _check_docker()
    stella_available = docker_available and _check_image(image)

    resolved_video = _resolve_video_path(frames_dir, video_path)
    skip = int(
        frame_skip
        if frame_skip is not None
        else os.getenv("STELLA_VIDEO_FRAME_SKIP", "5")
    )

    if not force and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached_source = cached.get("source")
        if cached_source == "stella_vslam" or not stella_available:
            logger.info(
                "Stella trajectory cache found (source=%s): %s",
                cached_source,
                manifest_path,
            )
            # Backfill geometry exports if map.msg exists but PLYs were never written.
            if cached_source == "stella_vslam" and (output_dir / "map.msg").is_file():
                if not (output_dir / "pointcloud.ply").is_file():
                    _export_stella_geometry(
                        output_dir,
                        image_source=resolved_video or frames_dir,
                        frame_skip=skip,
                    )
                cached["artifacts"] = _collect_geometry_artifacts(output_dir)
                manifest_path.write_text(
                    json.dumps(cached, indent=2) + "\n", encoding="utf-8"
                )
            return cached
        logger.warning(
            "Ignoring synthetic Stella cache at %s — Docker image %s is available; re-running SLAM.",
            manifest_path,
            image,
        )

    if stella_available:
        if resolved_video is not None:
            trajectory = _run_stella_video(
                resolved_video, frames_dir, output_dir, image, skip
            )
        else:
            logger.warning(
                "No source video found for Stella — using image-dir mode on %s "
                "(sparse keyframes often fail SLAM).",
                frames_dir,
            )
            trajectory = _run_stella_images(frames_dir, output_dir, image, skip=1)
    else:
        logger.warning(
            "Stella/Docker not available (image=%s) — using synthetic linear trajectory.",
            image,
        )
        trajectory = _synthetic_trajectory(frames_dir)

    if trajectory.get("source") == "stella_vslam":
        trajectory["artifacts"] = _collect_geometry_artifacts(output_dir)

    manifest_path.write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Trajectory source=%s poses=%d → %s",
        trajectory.get("source"),
        len(trajectory.get("poses") or {}),
        manifest_path,
    )
    return trajectory


def _check_docker() -> bool:
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _check_image(image: str) -> bool:
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _resolve_vocab_dir() -> Path:
    env = os.getenv("STELLA_VOCAB_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    for candidate in _DEFAULT_VOCAB_CANDIDATES:
        if (candidate / "orb_vocab.fbow").is_file():
            return candidate.resolve()
    return _DEFAULT_VOCAB_CANDIDATES[0].resolve()


def _resolve_video_path(frames_dir: Path, video_path: Path | None) -> Path | None:
    if video_path is not None:
        p = Path(video_path).expanduser().resolve()
        if p.is_file():
            return p
        logger.warning("Stella video_path not found: %s", p)

    ts_map = frames_dir / "timestamp_map.json"
    if ts_map.is_file():
        try:
            data = json.loads(ts_map.read_text(encoding="utf-8"))
            raw = data.get("video")
            if raw:
                p = Path(raw).expanduser().resolve()
                if p.is_file():
                    return p
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s: %s", ts_map, exc)

    meta = frames_dir.parent / "run_meta.json"
    if meta.is_file():
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            raw = data.get("input_path")
            if raw:
                p = Path(raw).expanduser().resolve()
                if p.is_file():
                    return p
        except (OSError, json.JSONDecodeError):
            pass
    return None


def _resolve_camera_yaml(*, width: int, height: int) -> Path:
    env = os.getenv("STELLA_CAMERA_YAML", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    # Prefer native 3840 config for full-res Insta360 / equirect video.
    if width >= 3000 or height >= 1500:
        if _DEFAULT_CAMERA_3840.is_file():
            return _DEFAULT_CAMERA_3840.resolve()
    if _DEFAULT_CAMERA_1920.is_file():
        return _DEFAULT_CAMERA_1920.resolve()
    return _DEFAULT_CAMERA_3840.resolve()


def _probe_image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:  # noqa: BLE001
        return 1920, 960


def _probe_video_size(path: Path) -> tuple[int, int]:
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0:s=x",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and "x" in (result.stdout or ""):
            w_s, h_s = result.stdout.strip().split("x", 1)
            return int(w_s), int(h_s)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError) as exc:
        logger.warning("ffprobe failed for %s: %s", path, exc)
    return 3840, 1920


def _run_stella_video(
    video_path: Path,
    frames_dir: Path,
    output_dir: Path,
    image: str,
    frame_skip: int,
) -> dict[str, Any]:
    width, height = _probe_video_size(video_path)
    camera_yaml = _resolve_camera_yaml(width=width, height=height)
    vocab_dir = _resolve_vocab_dir()
    if not (vocab_dir / "orb_vocab.fbow").is_file():
        logger.error("ORB vocabulary missing at %s/orb_vocab.fbow", vocab_dir)
        return _synthetic_trajectory(frames_dir)
    if not camera_yaml.is_file():
        logger.error("Camera YAML missing: %s", camera_yaml)
        return _synthetic_trajectory(frames_dir)

    _prepare_output_dir(output_dir, camera_yaml)
    video_path = video_path.resolve()
    host_dir = video_path.parent
    video_name = video_path.name

    inner = (
        "cd /stella_vslam_examples/build && "
        "./run_video_slam "
        "-v /vocab/orb_vocab.fbow "
        f"-m /input/{video_name} "
        "-c /output/camera.yaml "
        f"--frame-skip {int(frame_skip)} "
        "--no-sleep --auto-term "
        "--viewer none "
        "--log-level info "
        "-t 0.0 "
        "--eval-log-dir /output "
        "--map-db-out /output/map.msg "
        "> /output/slam.log 2>&1"
    )
    ok = _docker_run_stella(
        image=image,
        mounts=[
            (host_dir, "/input", True),
            (vocab_dir, "/vocab", True),
            (output_dir, "/output", False),
        ],
        inner=inner,
        output_dir=output_dir,
    )
    if not ok:
        return _synthetic_trajectory(frames_dir)

    tum = _find_trajectory_file(output_dir)
    if tum is None:
        logger.error(
            "Stella video SLAM produced no trajectory. slam.log_tail=%s",
            _tail_file(output_dir / "slam.log", 40),
        )
        return _synthetic_trajectory(frames_dir)

    trajectory = _map_tum_to_keyframes(tum, frames_dir)
    _export_stella_geometry(
        output_dir,
        image_source=video_path,
        frame_skip=frame_skip,
    )
    return trajectory


def _run_stella_images(
    frames_dir: Path,
    output_dir: Path,
    image: str,
    frame_skip: int,
) -> dict[str, Any]:
    """Image-dir mode: stage JPG-only dir (exclude timestamp_map.json etc.)."""
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        return _synthetic_trajectory(frames_dir)

    width, height = _probe_image_size(frame_paths[0])
    camera_yaml = _resolve_camera_yaml(width=width, height=height)
    vocab_dir = _resolve_vocab_dir()
    if not (vocab_dir / "orb_vocab.fbow").is_file() or not camera_yaml.is_file():
        return _synthetic_trajectory(frames_dir)

    _prepare_output_dir(output_dir, camera_yaml)
    clean_dir = output_dir / "slam_frames"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(frame_paths, start=1):
        dst = clean_dir / f"frame_{i:04d}.jpg"
        if not dst.exists():
            try:
                dst.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dst)

    inner = (
        "cd /stella_vslam_examples/build && "
        "./run_image_slam "
        "-v /vocab/orb_vocab.fbow "
        "-d /frames "
        "-c /output/camera.yaml "
        f"--frame-skip {int(frame_skip)} "
        "--no-sleep --auto-term "
        "--viewer none "
        "--log-level info "
        "-t 0.0 "
        "--eval-log-dir /output "
        "--map-db-out /output/map.msg "
        "> /output/slam.log 2>&1"
    )
    ok = _docker_run_stella(
        image=image,
        mounts=[
            (clean_dir, "/frames", True),
            (vocab_dir, "/vocab", True),
            (output_dir, "/output", False),
        ],
        inner=inner,
        output_dir=output_dir,
    )
    if not ok:
        return _synthetic_trajectory(frames_dir)

    tum = _find_trajectory_file(output_dir)
    if tum is None:
        logger.error(
            "Stella image SLAM produced no trajectory. slam.log_tail=%s",
            _tail_file(output_dir / "slam.log", 40),
        )
        return _synthetic_trajectory(frames_dir)

    trajectory = _parse_stella_trajectory_by_index(tum, frame_paths)
    _export_stella_geometry(
        output_dir,
        image_source=frames_dir,
        frame_skip=frame_skip,
    )
    return trajectory


def _resolve_pipeline_dir() -> Path | None:
    env = os.getenv("STELLA_PIPELINE_DIR", "").strip()
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "export_map.py").is_file():
            return p
        logger.warning("STELLA_PIPELINE_DIR missing export_map.py: %s", p)
    for candidate in _DEFAULT_PIPELINE_CANDIDATES:
        if (candidate / "export_map.py").is_file():
            return candidate.resolve()
    return None


def _normalize_tum_names(output_dir: Path) -> None:
    """Match vpa-pipeline naming: *.txt → *.tum for export scripts."""
    for src_name, dst_name in (
        ("frame_trajectory.txt", "frame_trajectory.tum"),
        ("keyframe_trajectory.txt", "keyframe_trajectory.tum"),
    ):
        src = output_dir / src_name
        dst = output_dir / dst_name
        if src.is_file():
            if dst.exists():
                dst.unlink()
            src.rename(dst)


def _collect_geometry_artifacts(output_dir: Path) -> dict[str, str]:
    arts: dict[str, str] = {}
    for name in _GEOMETRY_ARTIFACT_NAMES:
        p = output_dir / name
        if p.is_file() and p.stat().st_size > 0:
            arts[name] = str(p.resolve())
    return arts


def _export_stella_geometry(
    output_dir: Path,
    *,
    image_source: Path | None,
    frame_skip: int,
) -> dict[str, str]:
    """
    Export point cloud + camera spheres from map.msg / TUM trajectories
    using vpa-pipeline's export scripts inside the stella-tools image.
    """
    output_dir = output_dir.resolve()
    _normalize_tum_names(output_dir)

    map_msg = output_dir / "map.msg"
    if not map_msg.is_file():
        logger.warning("No map.msg — skipping geometry export")
        return _collect_geometry_artifacts(output_dir)

    pipeline = _resolve_pipeline_dir()
    tools_image = (
        (os.getenv("STELLA_TOOLS_IMAGE") or "").strip()
        or "vpa-pipeline-stella-tools:latest"
    )
    if pipeline is None:
        logger.warning(
            "Stella export pipeline not found (set STELLA_PIPELINE_DIR). "
            "Skipping pointcloud/camera spheres export."
        )
        return _collect_geometry_artifacts(output_dir)
    if not _check_image(tools_image):
        logger.warning(
            "Stella tools image missing (%s) — skipping geometry export. "
            "Build with: docker compose --profile build build stella-tools",
            tools_image,
        )
        return _collect_geometry_artifacts(output_dir)

    export_map = pipeline / "export_map.py"
    export_spheres = pipeline / "export_camera_spheres.py"
    mounts: list[Path] = [output_dir]
    if image_source is not None and Path(image_source).exists():
        src = Path(image_source).resolve()
        mounts.append(src if src.is_dir() else src.parent)

    map_args = [str(map_msg), "-o", str(output_dir), "--frame-skip", str(int(frame_skip))]
    if image_source is not None and Path(image_source).exists():
        map_args += ["--image-source", str(Path(image_source).resolve())]

    logger.info("Exporting Stella point cloud from %s", map_msg)
    if not _run_stella_tools_python(export_map, map_args, mounts=mounts, tools_image=tools_image):
        logger.error("export_map.py failed — point cloud may be missing")
    else:
        # Canonical names used by vpa review bundles
        for src_name, dst_name in (
            ("landmarks.ply", "pointcloud.ply"),
            ("landmarks.pcd", "pointcloud.pcd"),
            ("keyframes.ply", "camera_poses.ply"),
        ):
            src = output_dir / src_name
            dst = output_dir / dst_name
            if src.is_file():
                shutil.copy2(src, dst)

    frame_tum = output_dir / "frame_trajectory.tum"
    if not frame_tum.is_file():
        frame_tum = output_dir / "frame_trajectory.txt"
    if export_spheres.is_file() and frame_tum.is_file():
        logger.info("Exporting camera frame spheres")
        _run_stella_tools_python(
            export_spheres,
            ["--tum", str(frame_tum), "-o", str(output_dir / "camera_frames_spheres.ply")],
            mounts=mounts,
            tools_image=tools_image,
        )

    kf_tum = output_dir / "keyframes.tum"
    if not kf_tum.is_file():
        kf_tum = output_dir / "keyframe_trajectory.tum"
    if export_spheres.is_file() and kf_tum.is_file():
        logger.info("Exporting camera keyframe spheres")
        _run_stella_tools_python(
            export_spheres,
            [
                "--tum", str(kf_tum),
                "-o", str(output_dir / "camera_keyframes_spheres.ply"),
                "--no-viewer-frame",
            ],
            mounts=mounts,
            tools_image=tools_image,
        )

    arts = _collect_geometry_artifacts(output_dir)
    logger.info(
        "Stella geometry artifacts: %s",
        ", ".join(sorted(arts.keys())) or "(none)",
    )
    return arts


def _run_stella_tools_python(
    script: Path,
    args: list[str],
    *,
    mounts: list[Path],
    tools_image: str,
) -> bool:
    """Run a vpa pipeline script inside the stella-tools image (open3d baked in)."""
    script = script.resolve()
    pipeline = script.parent
    uid = os.getuid()
    gid = os.getgid()

    vols: list[str] = [
        "-v", f"{pipeline}:{pipeline}:ro",
    ]
    seen = {str(pipeline)}
    for m in mounts:
        host = Path(m).resolve()
        bind = host if host.is_dir() else host.parent
        key = str(bind)
        if key in seen:
            continue
        seen.add(key)
        vols += ["-v", f"{bind}:{bind}"]

    cmd = [
        "docker", "run", "--rm",
        "--user", f"{uid}:{gid}",
        *vols,
        "-e", "HOME=/tmp",
        "-e", f"PYTHONPATH={pipeline}",
        "-w", str(pipeline),
        tools_image,
        # Image ENTRYPOINT is already python3
        str(script), *args,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        logger.error("stella-tools timed out running %s", script.name)
        return False
    if result.returncode != 0:
        logger.error(
            "stella-tools %s failed (rc=%s): stdout=%s stderr=%s",
            script.name,
            result.returncode,
            (result.stdout or "")[-500:],
            (result.stderr or "")[-800:],
        )
        return False
    if result.stdout:
        logger.info("%s: %s", script.name, result.stdout.strip()[-300:])
    return True


def _prepare_output_dir(output_dir: Path, camera_yaml: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(camera_yaml, output_dir / "camera.yaml")
    for stale in (
        "frame_trajectory.txt",
        "frame_trajectory.tum",
        "keyframe_trajectory.txt",
        "keyframe_trajectory.tum",
        "map.msg",
        "slam.log",
        "track_times.txt",
        "landmarks.ply",
        "landmarks.pcd",
        "keyframes.ply",
        "keyframes.tum",
        "pointcloud.ply",
        "pointcloud.pcd",
        "camera_poses.ply",
        "camera_frames_spheres.ply",
        "camera_keyframes_spheres.ply",
    ):
        p = output_dir / stale
        if p.exists():
            p.unlink()


def _docker_run_stella(
    *,
    image: str,
    mounts: list[tuple[Path, str, bool]],
    inner: str,
    output_dir: Path,
) -> bool:
    uid = os.getuid()
    gid = os.getgid()

    def _build(with_gpus: bool) -> list[str]:
        cmd = ["docker", "run", "--rm"]
        if with_gpus:
            cmd += ["--gpus", "all"]
        cmd += ["--user", f"{uid}:{gid}"]
        for host, container, ro in mounts:
            suffix = ":ro" if ro else ""
            cmd += ["-v", f"{host.resolve()}:{container}{suffix}"]
        cmd += [image, "-c", inner]
        return cmd

    logger.info("Running Stella SLAM: %s", inner[:120] + "...")
    try:
        result = subprocess.run(_build(True), capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        logger.error("Stella SLAM timed out")
        return False

    if result.returncode != 0:
        logger.error(
            "Stella docker failed (rc=%s). stderr=%s slam.log_tail=%s",
            result.returncode,
            (result.stderr or "")[-800:],
            _tail_file(output_dir / "slam.log", 40),
        )
        err = (result.stderr or "").lower()
        if result.returncode == 125 or "nvidia" in err or "gpu" in err:
            logger.warning("Retrying Stella without --gpus all")
            result = subprocess.run(_build(False), capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                logger.error(
                    "Stella retry failed (rc=%s). stderr=%s slam.log_tail=%s",
                    result.returncode,
                    (result.stderr or "")[-800:],
                    _tail_file(output_dir / "slam.log", 40),
                )
                return False
        else:
            return False
    return True


def _find_trajectory_file(output_dir: Path) -> Path | None:
    for name in (
        "frame_trajectory.txt",
        "frame_trajectory.tum",
        "keyframe_trajectory.txt",
        "keyframe_trajectory.tum",
    ):
        p = output_dir / name
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _tail_file(path: Path, n: int) -> str:
    if not path.exists():
        return "(missing)"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError as exc:
        return f"(unreadable: {exc})"


def _load_tum_poses(trajectory_file: Path) -> list[tuple[float, float, float, float]]:
    """Return list of (timestamp, x, y, z)."""
    poses: list[tuple[float, float, float, float]] = []
    for line in trajectory_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        poses.append(
            (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
        )
    return poses


def _load_keyframe_timestamps(frames_dir: Path) -> list[tuple[str, float, int]]:
    """Return [(frame_name, timestamp_s, frame_index), ...] ordered by time."""
    ts_map_path = frames_dir / "timestamp_map.json"
    if ts_map_path.is_file():
        try:
            data = json.loads(ts_map_path.read_text(encoding="utf-8"))
            frames = data.get("frames") or {}
            rows: list[tuple[str, float, int]] = []
            for name, meta in frames.items():
                if not str(name).startswith("frame_"):
                    continue
                rows.append(
                    (
                        str(name),
                        float(meta.get("timestamp_s", 0.0)),
                        int(meta.get("index", 0)),
                    )
                )
            if rows:
                rows.sort(key=lambda r: (r[1], r[2]))
                return rows
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Bad timestamp_map.json: %s", exc)

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    return [(p.name, float(i), i) for i, p in enumerate(frame_paths)]


def _map_tum_to_keyframes(trajectory_file: Path, frames_dir: Path) -> dict[str, Any]:
    tum = _load_tum_poses(trajectory_file)
    keyframes = _load_keyframe_timestamps(frames_dir)
    if not tum or not keyframes:
        return _synthetic_trajectory(frames_dir)

    # Nearest TUM pose by timestamp for each analysis keyframe.
    poses: dict[str, dict[str, Any]] = {}
    tum_ts = [t[0] for t in tum]
    for name, ts, idx in keyframes:
        # binary-search nearest
        lo, hi = 0, len(tum_ts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if tum_ts[mid] < ts:
                lo = mid + 1
            else:
                hi = mid
        best = lo
        if best > 0 and abs(tum_ts[best - 1] - ts) <= abs(tum_ts[best] - ts):
            best = best - 1
        _t, x, y, z = tum[best]
        poses[name] = {
            "x": x,
            "y": y,
            "z": z,
            "frame_index": idx if idx else best,
            "slam_timestamp_s": tum_ts[best],
            "keyframe_timestamp_s": ts,
        }

    return {
        "source": "stella_vslam",
        "slam_mode": "video",
        "n_slam_poses": len(tum),
        "poses": poses,
    }


def _parse_stella_trajectory_by_index(
    trajectory_file: Path, frame_paths: list[Path]
) -> dict[str, Any]:
    tum = _load_tum_poses(trajectory_file)
    if not tum:
        return _synthetic_trajectory(frame_paths[0].parent if frame_paths else Path("."))

    poses: dict[str, dict[str, Any]] = {}
    for i, (ts, x, y, z) in enumerate(tum):
        if i >= len(frame_paths):
            break
        name = frame_paths[i].name
        poses[name] = {
            "x": x,
            "y": y,
            "z": z,
            "frame_index": i,
            "slam_timestamp_s": ts,
        }
    if not poses:
        return _synthetic_trajectory(frame_paths[0].parent)

    return {
        "source": "stella_vslam",
        "slam_mode": "images",
        "n_slam_poses": len(tum),
        "poses": poses,
    }


def _synthetic_trajectory(frames_dir: Path) -> dict[str, Any]:
    frame_paths = sorted(Path(frames_dir).glob("frame_*.jpg"))
    if not frame_paths:
        for suffix in ("*.png", "*.jpeg", "*.webp", "*.jpg"):
            frame_paths = sorted(Path(frames_dir).glob(suffix))
            if frame_paths:
                break

    poses: dict[str, dict[str, Any]] = {}
    n = max(1, len(frame_paths))
    for i, path in enumerate(frame_paths):
        t = i / (n - 1) if n > 1 else 0.0
        poses[path.name] = {"x": t * 10.0, "y": 0.0, "z": 0.0, "frame_index": i}

    return {"source": "synthetic_linear", "poses": poses}
