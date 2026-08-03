"""
Reusable pipeline stages for agent tools.

Stages cache frames, SigLIP index, and last detection/count results under run_dir
so chat tools do not restart the world on every turn.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from agent.logging import ProcessLogger, get_logger
from pipeline.edm.edm_matcher import EDMMatcher
from pipeline.edm.edm_tracker import MultiWindowTracker, RawDetection
from pipeline.frame_extractor import (
    FrameInfo,
    load_frames_from_directory,
    load_or_extract_keyframes,
)
from pipeline.gemini_detector import DetectionResult, detect_objects
from pipeline.overlays import write_instance_overlays, write_overlays
from pipeline.query_parser import parse_query, siglip_retrieval_query
from pipeline.siglip_retriever import RetrievalHit, SigLIPRetriever
from pipeline.window_builder import build_windows

logger = logging.getLogger(__name__)

ProgressCb = Callable[[str, int, str], None]


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _detect_max_frames() -> int:
    """Max frames sent to Gemini for bbox detect / VLM estimate (not SCENE_SAMPLE_FRAMES)."""
    return max(1, _env_int("DETECT_MAX_FRAMES", 5))


def _clear_dir_files(path: Path) -> None:
    if not path.is_dir():
        return
    for p in path.iterdir():
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass


def _reset_detection_artifacts(ctx: RunContext) -> None:
    """Drop prior overlays/instances so Detection tab only shows the current query."""
    _clear_dir_files(ctx.run_dir / "overlays")
    _clear_dir_files(ctx.run_dir / "overlays_instances")
    _write_json(
        ctx.run_dir / "instances.json",
        {"totals": {"instances": 0, "by_category": {}}, "instances": []},
    )
    result_path = ctx.run_dir / "result.json"
    if result_path.is_file():
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev = {}
        if isinstance(prev, dict):
            prev.pop("instances", None)
            prev.pop("windows", None)
            _write_json(result_path, prev)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _write_status(run_dir: Path, stage: str, pct: int, msg: str) -> None:
    path = run_dir / "status.json"
    prev: dict[str, Any] = {}
    if path.is_file():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev = {}
    payload: dict[str, Any] = {
        "stage": stage,
        "percent": pct,
        "message": msg,
        "updated_at": time.time(),
    }
    if prev.get("scan_date"):
        payload["scan_date"] = prev["scan_date"]
    _write_json(path, payload)


@dataclass
class RunContext:
    """Cached handle for a single run directory."""

    run_dir: Path
    frames: list[FrameInfo] = field(default_factory=list)
    retriever: SigLIPRetriever | None = None
    plog: ProcessLogger | None = None
    input_path: Path | None = None

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.plog is None:
            self.plog = get_logger(self.run_dir)

    @property
    def frames_dir(self) -> Path:
        return self.run_dir / "frames"

    def ensure_frames(self, input_path: Path | None = None) -> list[FrameInfo]:
        if self.frames:
            return self.frames
        meta_path = self.run_dir / "run_meta.json"
        src = input_path or self.input_path
        if src is None and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            raw = meta.get("input_path")
            if raw:
                src = Path(raw)
        if src is None:
            # Try loading existing frames only
            if self.frames_dir.is_dir() and any(self.frames_dir.glob("frame_*.jpg")):
                with self.plog.span("load_cached_frames"):
                    self.frames = load_frames_from_directory(self.frames_dir)
                return self.frames
            raise FileNotFoundError(f"No frames and no input_path for run {self.run_dir}")

        self.input_path = Path(src)
        _write_json(meta_path, {"input_path": str(self.input_path)})

        with self.plog.span("extract_frames", meta={"input": str(self.input_path)}) as ctx:
            if self.input_path.is_dir():
                if self.input_path.resolve() != self.frames_dir.resolve():
                    self.frames_dir.mkdir(parents=True, exist_ok=True)
                    if not any(self.frames_dir.iterdir()):
                        shutil.copytree(str(self.input_path), str(self.frames_dir), dirs_exist_ok=True)
                self.frames = load_frames_from_directory(self.frames_dir)
            else:
                self.frames, reused = load_or_extract_keyframes(
                    self.input_path,
                    self.frames_dir,
                    stride_seconds=float(os.getenv("FRAME_STRIDE_SECONDS", "3")),
                )
                ctx["meta"]["reused"] = reused
            ctx["meta"]["n_frames"] = len(self.frames)
            _write_json(self.run_dir / "frame_index.json", {
                "total_frames": len(self.frames),
                "frames": [
                    {"name": f.name, "index": f.index, "timestamp_s": f.timestamp_s}
                    for f in self.frames
                ],
            })
        return self.frames

    def ensure_retriever(self) -> SigLIPRetriever:
        self.ensure_frames()
        if self.retriever is not None:
            return self.retriever
        with self.plog.span("siglip_build_index", meta={"n_frames": len(self.frames)}) as ctx:
            cache = self.run_dir / "siglip_cache"
            self.retriever = SigLIPRetriever(cache)
            self.retriever.build_index(self.frames)
            ctx["meta"]["cache"] = str(cache)
        return self.retriever


def bootstrap_run(
    *,
    input_path: Path,
    run_dir: Path,
    seed_query: str | None = None,
    scan_date: str | None = None,
) -> dict[str, Any]:
    """Extract frames (+ optional query parse). Does not run detection."""
    from datetime import date

    ctx = RunContext(run_dir=run_dir, input_path=Path(input_path))
    _write_status(run_dir, "bootstrap", 5, "Extracting frames")
    frames = ctx.ensure_frames(Path(input_path))
    sd = (scan_date or "").strip() or date.today().isoformat()
    out: dict[str, Any] = {
        "run_id": run_dir.name,
        "input_path": str(input_path),
        "total_frames": len(frames),
        "scan_date": sd,
        "status": "ready",
    }
    if seed_query and seed_query.strip():
        with ctx.plog.span("parse_seed_query") as span:
            parsed = parse_query(seed_query.strip())
            span["meta"]["target_label"] = parsed.get("target_label")
            _write_json(run_dir / "query_result.json", parsed)
            out["seed_query"] = seed_query
            out["query_result"] = parsed
    _write_json(run_dir / "result.json", out)
    # Preserve scan_date in status for listings
    status_payload = {
        "stage": "ready",
        "percent": 100,
        "message": f"Ready — {len(frames)} frames extracted",
        "scan_date": sd,
        "updated_at": time.time(),
    }
    (run_dir / "status.json").write_text(json.dumps(status_payload))
    return out


def retrieve_top_k(
    ctx: RunContext,
    query_text: str,
    *,
    top_k: int | None = None,
    retrieval_hard: bool = False,
) -> dict[str, Any]:
    """SigLIP retrieval with score-gate degraded status + visual evidence cards."""
    retriever = ctx.ensure_retriever()
    k = top_k or _env_int("RETRIEVAL_TOP_K", 30)
    score_min = _env_float("RETRIEVAL_SCORE_MIN", 0.12)

    with ctx.plog.span("siglip_retrieve", event_prefix="tool", meta={"top_k": k, "query": query_text[:80]}) as span:
        hits: list[RetrievalHit] = retriever.retrieve(query_text, top_k=k, frames=ctx.frames)
        max_score = float(hits[0].score) if hits else 0.0
        degraded = bool(retrieval_hard) or max_score < score_min
        status = "degraded" if degraded else "ok"
        run_id = ctx.run_dir.name
        hit_rows: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        for i, h in enumerate(hits):
            yaw = int(getattr(h, "best_yaw_deg", 0) or 0)
            crop = ctx.run_dir / "siglip_cache" / "crops" / Path(h.frame_name).stem / f"yaw_{yaw}.jpg"
            frame_url = f"/outputs/{run_id}/frames/{h.frame_name}"
            crop_url = f"/outputs/{run_id}/siglip_cache/crops/{Path(h.frame_name).stem}/yaw_{yaw}.jpg" if crop.is_file() else None
            row = {
                "rank": i + 1,
                "frame": h.frame_name,
                "score": round(h.score, 6),
                "best_yaw": yaw,
                "path": str(h.frame_path),
                "frame_url": frame_url,
                "crop_url": crop_url,
            }
            hit_rows.append(row)
            evidence.append({
                "frame": h.frame_name,
                "score": round(h.score, 6),
                "detected": None,  # retrieval only — no Gemini boxes yet
                "n_detections": 0,
                "best_yaw": yaw,
                "overlay_url": crop_url,  # prefer best-yaw crop for thumbnails
                "frame_url": frame_url,
            })
        payload = {
            "status": status,
            "top_k": k,
            "max_score": round(max_score, 6),
            "score_min": score_min,
            "retrieval_hard": retrieval_hard,
            "message": (
                "Retrieval confidence low or class marked retrieval_hard; treat results cautiously."
                if degraded else "OK"
            ),
            "hits": hit_rows,
            # Chat UI reads tool_data.evidence for thumbnails
            "evidence": evidence[:12],
        }
        span["status"] = status
        span["meta"]["max_score"] = max_score
        span["meta"]["n_hits"] = len(hits)
        _write_json(ctx.run_dir / "retrieved_frames.json", payload)
        _write_json(ctx.run_dir / "latest_evidence.json", {
            "target_label": query_text[:80],
            "source": "retrieve_frames",
            "n_frames_with_detections": 0,
            "n_detections": 0,
            "n_retrieved": len(hits),
            "status": status,
            "evidence": evidence[:12],
            "updated_at": time.time(),
        })
        return payload


def _detect_on_frames(
    ctx: RunContext,
    frame_names: list[str],
    *,
    target_label: str,
    target_description: str,
) -> dict[str, list[Any]]:
    """Run Gemini detection on named frames; return detections_by_frame."""
    budget = _detect_max_frames()
    if len(frame_names) > budget:
        frame_names = frame_names[:budget]
    # Always replace prior Detection-tab artifacts — never accumulate across queries.
    _reset_detection_artifacts(ctx)
    name_to_path = {f.name: f.path for f in ctx.frames}
    api_key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    workers = _env_int("GEMINI_WORKERS", 4)
    detections_by_frame: dict[str, list[Any]] = {}
    det_dicts: list[dict[str, Any]] = []

    def _one(name: str):
        path = name_to_path.get(name)
        if not path or not path.exists():
            return name, []
        img = Image.open(path).convert("RGB")
        result: DetectionResult = detect_objects(
            img,
            target_label=target_label,
            target_description=target_description,
            api_key=api_key,
            model=model,
            frame_name=name,
        )
        return name, result.instances

    with ctx.plog.span("gemini_detect", meta={"n_frames": len(frame_names), "label": target_label}) as span:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_one, n): n for n in frame_names}
            for fut in as_completed(futs):
                name, instances = fut.result()
                detections_by_frame[name] = instances
                for inst in instances:
                    det_dicts.append({
                        "frame": name,
                        "category": inst.category,
                        "bbox_xyxy": list(inst.bbox_xyxy),
                        "confidence": inst.confidence,
                    })
        span["meta"]["n_dets"] = len(det_dicts)
        jl = ctx.run_dir / "detections.jsonl"
        with open(jl, "w", encoding="utf-8") as f:
            for row in det_dicts:
                f.write(json.dumps(row) + "\n")
        _write_json(ctx.run_dir / "raw_detections.json", det_dicts)
        # Rewrite overlays for this query only (dir already cleared above).
        from pipeline.overlays import write_overlays
        write_overlays(ctx.run_dir, det_dicts)
        _publish_latest_evidence(ctx, target_label, detections_by_frame, det_dicts)
    return detections_by_frame


def _publish_latest_evidence(
    ctx: RunContext,
    target_label: str,
    detections_by_frame: dict[str, list[Any]],
    det_dicts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist evidence cards for Detection panel + chat thumbnails."""
    run_id = ctx.run_dir.name
    bust = int(time.time())
    evidence: list[dict[str, Any]] = []
    for frame_name, insts in detections_by_frame.items():
        if not insts:
            continue
        overlay = ctx.run_dir / "overlays" / frame_name
        evidence.append({
            "frame": frame_name,
            "detected": True,
            "n_detections": len(insts),
            "detections": [
                {
                    "category": getattr(inst, "category", target_label),
                    "bbox_xyxy": list(getattr(inst, "bbox_xyxy", []) or []),
                    "confidence": float(getattr(inst, "confidence", 0) or 0),
                }
                for inst in insts
            ],
            "overlay_url": (
                f"/outputs/{run_id}/overlays/{frame_name}?t={bust}"
                if overlay.exists() else None
            ),
            "frame_url": f"/outputs/{run_id}/frames/{frame_name}",
        })
    evidence.sort(key=lambda e: e.get("n_detections", 0), reverse=True)
    payload = {
        "target_label": target_label,
        "n_frames_with_detections": len(evidence),
        "n_detections": len(det_dicts),
        "evidence": evidence,
        "updated_at": time.time(),
    }
    _write_json(ctx.run_dir / "latest_evidence.json", payload)
    return evidence


def _evidence_cards(
    ctx: RunContext,
    *,
    frame_names: list[str],
    detections_by_frame: dict[str, list[Any]],
    scores: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    run_id = ctx.run_dir.name
    bust = int(time.time())
    cards: list[dict[str, Any]] = []
    for name in frame_names:
        dets = detections_by_frame.get(name) or []
        overlay = ctx.run_dir / "overlays" / name
        cards.append({
            "frame": name,
            "score": float((scores or {}).get(name) or 0.0),
            "detected": bool(dets),
            "n_detections": len(dets),
            "detections": [
                {
                    "category": getattr(d, "category", ""),
                    "bbox_xyxy": list(getattr(d, "bbox_xyxy", []) or []),
                    "confidence": float(getattr(d, "confidence", 0) or 0),
                }
                for d in dets
            ],
            "overlay_url": (
                f"/outputs/{run_id}/overlays/{name}?t={bust}"
                if (overlay.exists() or dets) else None
            ),
            "frame_url": f"/outputs/{run_id}/frames/{name}",
            "pose_xyz": None,
        })
    return cards


def _instances_from_detection_fallback(
    ctx: RunContext,
    *,
    target_label: str,
    detections_by_frame: dict[str, list[Any]],
) -> dict[str, Any]:
    """
    Build a lightweight pseudo-instance payload from raw detections only.

    This is used when EDM is disabled/unavailable. We take the densest single
    frame as the best cardinality estimate and synthesize one instance per
    detection in that frame.
    """
    if not detections_by_frame:
        return {"totals": {"instances": 0, "by_category": {}}, "instances": []}

    # Pick the frame with the most detections for conservative one-view counting.
    best_frame = max(detections_by_frame.keys(), key=lambda n: len(detections_by_frame.get(n) or []))
    best_dets = detections_by_frame.get(best_frame) or []
    ts_by_name = {f.name: float(f.timestamp_s) for f in ctx.frames}

    instances: list[dict[str, Any]] = []
    for i, inst in enumerate(best_dets, start=1):
        bbox = list(getattr(inst, "bbox_xyxy", []) or [])
        conf = float(getattr(inst, "confidence", 0) or 0)
        cat = str(getattr(inst, "category", target_label) or target_label)
        instances.append({
            "instance_id": f"{target_label}_fb_{i:03d}",
            "display_name": f"{target_label.replace('_', ' ').title()} FB {i:03d}",
            "category": cat,
            "detection_count": 1,
            "best": {
                "frame": best_frame,
                "timestamp_s": ts_by_name.get(best_frame, 0.0),
                "bbox_xyxy": bbox,
                "confidence": conf,
                "image_size": {"width": 0, "height": 0},
            },
            "frames": [{
                "frame": best_frame,
                "timestamp_s": ts_by_name.get(best_frame, 0.0),
                "bbox_xyxy": bbox,
                "confidence": conf,
                "image_size": {"width": 0, "height": 0},
            }],
        })

    by_cat = {target_label: len(instances)} if instances else {}
    return {"totals": {"instances": len(instances), "by_category": by_cat}, "instances": instances}


def count_instances_edm(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full instance-track path: retrieve → windows → detect → EDM."""
    ctx.ensure_frames()
    use_edm = (os.getenv("USE_EDM", "false").strip().lower() in {"1", "true", "yes"})
    if retrieval is None:
        retrieval = retrieve_top_k(
            ctx,
            siglip_retrieval_query(target_label, description=target_description),
        )
    windows = []
    retrieved_hits = retrieval.get("hits") or []
    if use_edm:
        # Rebuild hits for window builder only when EDM is enabled.
        from pipeline.siglip_retriever import RetrievalHit
        hits = [
            RetrievalHit(
                frame_name=h["frame"],
                frame_path=Path(h.get("path") or ctx.frames_dir / h["frame"]),
                score=float(h["score"]),
                best_yaw_deg=int(h.get("best_yaw") or 0),
                frame_index=0,
            )
            for h in retrieved_hits
        ]

        with ctx.plog.span("window_build") as span:
            windows = build_windows(hits, ctx.frames)
            span["meta"]["n_windows"] = len(windows)

        all_window_names: list[str] = []
        seen: set[str] = set()
        for w in windows:
            for name in w.frame_names:
                if name not in seen:
                    seen.add(name)
                    all_window_names.append(name)
        max_frames = _detect_max_frames()
        detect_names = all_window_names[:max_frames]
    else:
        # EDM disabled: skip temporal windows/expansion; detect directly on top retrieved hits.
        max_frames = _detect_max_frames()
        detect_names = [h["frame"] for h in retrieved_hits[:max_frames]]

    detections_by_frame = _detect_on_frames(
        ctx, detect_names,
        target_label=target_label,
        target_description=target_description,
    )
    fallback_reason = ""
    if use_edm:
        with ctx.plog.span("edm_track", meta={"n_windows": len(windows)}) as span:
            matcher = EDMMatcher()
            multi = MultiWindowTracker(matcher)
            for w in windows:
                wt = multi.add_window(w.frame_paths, w.frame_names)
                for local_idx, (name, path) in enumerate(zip(w.frame_names, w.frame_paths)):
                    if path.exists():
                        try:
                            img_size = Image.open(path).size
                        except Exception:  # noqa: BLE001
                            img_size = (0, 0)
                    else:
                        img_size = (0, 0)
                    raw_dets = [
                        RawDetection(
                            category=inst.category,
                            frame_name=name,
                            timestamp_s=next((f.timestamp_s for f in ctx.frames if f.name == name), 0.0),
                            bbox_xyxy=list(inst.bbox_xyxy),
                            confidence=inst.confidence,
                            image_size=img_size,
                        )
                        for inst in detections_by_frame.get(name, [])
                    ]
                    wt.feed_frame(local_idx, raw_dets)
            multi.flush_all()
            payload = multi.merged_instances_payload()
            span["meta"]["n_instances"] = payload.get("totals", {}).get("instances", 0)
    else:
        fallback_reason = "USE_EDM=false"
        payload = _instances_from_detection_fallback(
            ctx,
            target_label=target_label,
            detections_by_frame=detections_by_frame,
        )

    _write_json(ctx.run_dir / "instances.json", payload)
    det_dicts = json.loads((ctx.run_dir / "raw_detections.json").read_text()) if (ctx.run_dir / "raw_detections.json").exists() else []
    try:
        write_overlays(ctx.run_dir, det_dicts)
        write_instance_overlays(ctx.run_dir, payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Overlay write failed: %s", exc)

    result = {
        "status": "ok",
        "target_label": target_label,
        "counting_mode": "instance_track",
        "count_method": "edm_track" if use_edm else "detection_fallback",
        "fallback_reason": fallback_reason or None,
        "retrieval_status": retrieval.get("status"),
        "instances": payload,
        "n_instances": payload.get("totals", {}).get("instances", 0),
        "by_category": payload.get("totals", {}).get("by_category", {}),
    }
    # Merge into result.json
    prev = {}
    if (ctx.run_dir / "result.json").exists():
        prev = json.loads((ctx.run_dir / "result.json").read_text())
    prev.update({
        "target_label": target_label,
        "target_description": target_description,
        "instances": payload,
        "retrieved_frames": len(retrieved_hits),
        "windows": len(windows),
    })
    _write_json(ctx.run_dir / "result.json", prev)
    return result


def count_stock_units(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect stock assemblies on retrieved frames; count unique detections (no EDM)."""
    ctx.ensure_frames()
    if retrieval is None:
        retrieval = retrieve_top_k(
            ctx,
            siglip_retrieval_query(target_label, description=target_description),
        )
    n = _detect_max_frames()
    frame_names = [h["frame"] for h in (retrieval.get("hits") or [])[:n]]
    detections_by_frame = _detect_on_frames(
        ctx, frame_names,
        target_label=target_label,
        target_description=target_description,
    )
    # Dedup heuristically: max detections in any single frame as lower bound,
    # plus unique frames with ≥1 detection as presence count
    per_frame_counts = {n: len(dets) for n, dets in detections_by_frame.items()}
    max_in_frame = max(per_frame_counts.values()) if per_frame_counts else 0
    frames_with = sum(1 for c in per_frame_counts.values() if c > 0)
    total_raw = sum(per_frame_counts.values())

    out = {
        "status": "ok" if retrieval.get("status") == "ok" else "degraded",
        "target_label": target_label,
        "counting_mode": "stock_unit",
        "unit_count_estimate": max_in_frame,  # conservative: densest single view
        "frames_with_detections": frames_with,
        "raw_detection_sum": total_raw,
        "message": (
            f"Estimated ~{max_in_frame} {target_label} unit(s) from densest frame "
            f"({frames_with} frames with detections). Not EDM-tracked."
        ),
        "retrieval_status": retrieval.get("status"),
        "per_frame_counts": per_frame_counts,
    }
    _write_json(ctx.run_dir / "stock_count.json", out)
    return out


def presence_coverage(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Presence in retrieved frames; fall back to scene stations if degraded."""
    ctx.ensure_frames()
    if retrieval is None:
        retrieval = retrieve_top_k(
            ctx,
            siglip_retrieval_query(target_label, description=target_description),
            retrieval_hard=True,
        )

    n = _detect_max_frames()
    frame_names = [h["frame"] for h in (retrieval.get("hits") or [])[:n]]
    detections_by_frame = _detect_on_frames(
        ctx, frame_names,
        target_label=target_label,
        target_description=target_description,
    )
    present_frames = [n for n, dets in detections_by_frame.items() if dets]
    station_hits: list[str] = []
    score_map = {h["frame"]: float(h.get("score") or 0) for h in (retrieval.get("hits") or [])}
    evidence = _evidence_cards(
        ctx,
        frame_names=frame_names,
        detections_by_frame=detections_by_frame,
        scores=score_map,
    )
    # Prefer detected frames first in the evidence list shown to users
    evidence = sorted(evidence, key=lambda e: (not e["detected"], -e.get("score", 0)))

    # Station fallback when degraded
    analyses_path = ctx.run_dir / "scene" / "frame_analyses.json"
    if retrieval.get("status") == "degraded" and analyses_path.exists():
        with ctx.plog.span("station_fallback") as span:
            analyses = json.loads(analyses_path.read_text())
            label_l = target_label.replace("_", " ").lower()
            for a in analyses:
                blob = " ".join([
                    str(a.get("objects_present") or ""),
                    str(a.get("equipment") or ""),
                    str(a.get("materials") or ""),
                ]).lower()
                if label_l in blob or target_label.lower() in blob:
                    station_hits.append(str(a.get("station_id")))
            span["meta"]["station_hits"] = len(station_hits)

    detected_evidence = [e for e in evidence if e.get("detected")]
    out = {
        "status": "ok",
        "target_label": target_label,
        "counting_mode": "presence",
        "present": bool(present_frames) or bool(station_hits),
        "frames_checked": len(frame_names),
        "frames_present": present_frames,
        "n_frames_present": len(present_frames),
        "station_fallback_hits": station_hits,
        "retrieval_status": retrieval.get("status"),
        "evidence": evidence,
        "message": (
            f"Present in {len(present_frames)}/{len(frame_names)} retrieved frames"
            + (f"; also mentioned in stations {station_hits}" if station_hits else "")
            + (
                f". Best evidence: {', '.join(e['frame'] for e in detected_evidence[:5])}."
                if detected_evidence else ""
            )
        ),
    }
    _write_json(ctx.run_dir / "presence.json", out)
    return out


def estimate_quantity(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
    user_question: str,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Soft VLM estimate from top retrieved frames (no track IDs)."""
    import base64
    import io
    import requests

    ctx.ensure_frames()
    if retrieval is None:
        retrieval = retrieve_top_k(
            ctx,
            siglip_retrieval_query(target_label, description=target_description),
        )
    n = _detect_max_frames()
    hits = (retrieval.get("hits") or [])[:n]
    if not hits:
        return {"status": "error", "message": "No frames to estimate from", "estimate": None}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    parts: list[dict[str, Any]] = []
    for h in hits:
        path = Path(h.get("path") or ctx.frames_dir / h["frame"])
        if not path.exists():
            continue
        img = Image.open(path).convert("RGB")
        img.thumbnail((1280, 1280))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}})

    parts.append({
        "text": (
            f"User question: {user_question}\n"
            f"Object of interest: {target_label} — {target_description}\n"
            "Give a rough quantity estimate from these 360° frames. "
            "Respond JSON: {\"estimate\": number_or_null, \"confidence\": \"low|medium\", \"note\": \"...\"}"
        )
    })

    with ctx.plog.span("vlm_estimate", event_prefix="tool") as span:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        r = requests.post(
            url,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
            },
            timeout=90,
        )
        if r.status_code != 200:
            span["status"] = "error"
            return {"status": "error", "message": r.text[:300], "estimate": None, "confidence": "low"}
        text = ""
        for p in ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []:
            if isinstance(p, dict) and "text" in p:
                text += p["text"]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = {"estimate": None, "confidence": "low", "note": text[:500]}
        parsed["status"] = "ok"
        parsed["confidence"] = parsed.get("confidence") or "low"
        parsed["counting_mode"] = "vlm_estimate"
        parsed["target_label"] = target_label
        parsed["disclaimer"] = "Soft visual estimate only — not instance-tracked."
        span["meta"]["estimate"] = parsed.get("estimate")
        _write_json(ctx.run_dir / "quantity_estimate.json", parsed)
        return parsed


def locate_object(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return top evidence frames + detections/overlays (and optional pose notes)."""
    if retrieval is None:
        retrieval = retrieve_top_k(
            ctx,
            siglip_retrieval_query(target_label, description=target_description),
        )
    n = _detect_max_frames()
    top = (retrieval.get("hits") or [])[:n]
    confirm_names = [h["frame"] for h in top]
    dets = _detect_on_frames(
        ctx, confirm_names,
        target_label=target_label,
        target_description=target_description,
    ) if confirm_names else {}

    traj_path = ctx.run_dir / "scene" / "stella_output" / "trajectory.json"
    poses: dict[str, Any] = {}
    if traj_path.exists():
        poses = (json.loads(traj_path.read_text()).get("poses") or {})

    score_map = {h["frame"]: float(h.get("score") or 0) for h in top}
    evidence = _evidence_cards(
        ctx,
        frame_names=confirm_names,
        detections_by_frame=dets,
        scores=score_map,
    )
    for card in evidence:
        pose = poses.get(card["frame"])
        if pose:
            card["pose_xyz"] = [pose["x"], pose["y"], pose["z"]]

    confirmed = [e for e in evidence if e.get("detected")]
    station_notes: list[str] = []
    analyses_path = ctx.run_dir / "scene" / "frame_analyses.json"
    if (retrieval.get("status") == "degraded" or not confirmed) and analyses_path.exists():
        analyses = json.loads(analyses_path.read_text())
        label_l = target_label.replace("_", " ").lower()
        for a in analyses:
            blob = str(a.get("objects_present") or "").lower()
            if label_l in blob or target_label.lower() in blob:
                station_notes.append(
                    f"{a.get('station_id')} (walk {float(a.get('walk_fraction') or 0):.0%}): {a.get('location') or ''}"
                )

    if confirmed:
        bits = [
            f"{e['frame']} ({e['n_detections']} box{'es' if e['n_detections'] != 1 else ''})"
            for e in confirmed[:5]
        ]
        location_text = (
            f"Yes — found {target_label} in {len(confirmed)} frame(s): {', '.join(bits)}. "
            "Annotated frames are shown below and in the Detection tab."
        )
    else:
        location_text = (
            f"No — no confident Gemini detections of {target_label} in the top retrieved frames. "
            f"Closest SigLIP matches: {', '.join(e['frame'] for e in evidence[:3]) or 'none'}."
        )
    if station_notes:
        location_text += " Station notes: " + "; ".join(station_notes[:3])

    out = {
        "status": "degraded" if retrieval.get("status") == "degraded" and not confirmed else "ok",
        "target_label": target_label,
        "present": bool(confirmed),
        "answer": "yes" if confirmed else "no",
        "location_text": location_text,
        "message": location_text,
        "evidence": evidence,
        "station_notes": station_notes,
        "retrieval_status": retrieval.get("status"),
    }
    _write_json(ctx.run_dir / "locate.json", out)
    return out


def answer_presence(
    ctx: RunContext,
    *,
    target_label: str,
    target_description: str,
) -> dict[str, Any]:
    """Deprecated alias — same pipeline as locate_object."""
    return locate_object(ctx, target_label=target_label, target_description=target_description)


def run_site_report(ctx: RunContext) -> dict[str, Any]:
    """Generate full scene understanding + HTML/PDF report."""
    from scene_understanding.stella_runner import run_stella
    from scene_understanding.trajectory_sampler import sample_trajectory
    from scene_understanding.frame_analyzer import analyse_all_stations
    from scene_understanding.site_synthesizer import synthesise_site_report
    from report.evidence_crops import generate_station_evidence
    from report.html_report import generate_html_report
    from report.pdf_report import generate_pdf

    ctx.ensure_frames()
    scene_dir = ctx.run_dir / "scene"
    evidence_dir = ctx.run_dir / "evidence"
    hf_token = os.getenv("HF_TOKEN", "")

    with ctx.plog.span("stella_trajectory") as span:
        # Prefer real Stella on the source video (sparse keyframes break SLAM).
        # Synthetic caches are invalidated inside run_stella when Docker is available.
        # STELLA_FORCE=1 always re-runs SLAM.
        stella_force = os.getenv("STELLA_FORCE", "").strip().lower() in ("1", "true", "yes")
        video_path = ctx.input_path if ctx.input_path and Path(ctx.input_path).is_file() else None
        trajectory = run_stella(
            ctx.frames_dir,
            scene_dir / "stella_output",
            video_path=video_path,
            force=stella_force,
        )
        span["meta"]["source"] = trajectory.get("source")
        span["meta"]["slam_mode"] = trajectory.get("slam_mode")
        span["meta"]["n_slam_poses"] = trajectory.get("n_slam_poses")
        span["meta"]["artifacts"] = list((trajectory.get("artifacts") or {}).keys())
        if trajectory.get("source") != "stella_vslam":
            logger.warning(
                "Site report geometric grounding using %s (not Stella SLAM). "
                "Check STELLA_VOCAB_DIR, source video path, Docker image, "
                "and scene/stella_output/slam.log.",
                trajectory.get("source"),
            )

    n_stations = _env_int("SCENE_SAMPLE_FRAMES", 20)
    with ctx.plog.span("sample_stations", meta={"n": n_stations}):
        stations = sample_trajectory(trajectory, ctx.frames_dir, n_stations=n_stations)

    with ctx.plog.span("analyse_stations", meta={"n": len(stations)}):
        station_analyses = analyse_all_stations(stations)
        _write_json(scene_dir / "frame_analyses.json", station_analyses)

    with ctx.plog.span("site_synthesis"):
        synthesis = synthesise_site_report(station_analyses)
        _write_json(scene_dir / "site_synthesis.json", synthesis)

    with ctx.plog.span("evidence_crops"):
        # Drop stale station_* folders from prior reports (station IDs are reused
        # when SCENE_SAMPLE_FRAMES changes, which otherwise leaves wrong images).
        active_station_ids = {
            str(a.get("station_id") or "")
            for a in station_analyses
            if a.get("station_id") and not a.get("error")
        }
        if evidence_dir.is_dir():
            for child in evidence_dir.iterdir():
                if child.is_dir() and child.name.startswith("station_") and child.name not in active_station_ids:
                    shutil.rmtree(child, ignore_errors=True)

        for analysis in station_analyses:
            if analysis.get("error"):
                continue
            sid = analysis["station_id"]
            fp = ctx.frames_dir / analysis["frame_name"]
            generate_station_evidence(
                sid, fp, analysis.get("bboxes") or [], evidence_dir / sid, hf_token=hf_token
            )

    # Site report is scene-only: do not pull prior chat detections / instances.json.
    result: dict[str, Any] = {"run_id": ctx.run_dir.name}
    if (ctx.run_dir / "result.json").exists():
        try:
            raw = json.loads((ctx.run_dir / "result.json").read_text())
            result["total_frames"] = raw.get("total_frames")
            result["run_id"] = raw.get("run_id") or ctx.run_dir.name
        except json.JSONDecodeError:
            pass
    result["stella_source"] = trajectory.get("source")

    with ctx.plog.span("html_report"):
        html_path = generate_html_report(
            result, station_analyses, synthesis, ctx.run_dir, evidence_dir=evidence_dir
        )

    with ctx.plog.span("pdf_report"):
        try:
            pdf_path = generate_pdf(
                html_path,
                run_dir=ctx.run_dir,
                station_analyses=station_analyses,
                site_synthesis=synthesis,
                run_result=result,
                evidence_dir=evidence_dir,
                include_instances=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF generation failed: %s", exc)
            pdf_path = None

    out = {
        "status": "done",
        "html_path": str(html_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
        "pdf_ready": bool(pdf_path and Path(pdf_path).suffix.lower() == ".pdf" and Path(pdf_path).is_file()),
        "n_stations": synthesis.get("n_stations"),
        "coverage_fraction": synthesis.get("coverage_fraction"),
        "report_preview": (synthesis.get("report_text") or "")[:1500],
        "stella_source": trajectory.get("source"),
        "geometry": trajectory.get("artifacts") or {},
    }
    _write_json(ctx.run_dir / "report_status.json", {**out, "ts": time.time()})
    return out
