#!/usr/bin/env python3
"""
Spatial GPT Pipeline — CLI entry point.

Usage:
    python run_pipeline.py --input /path/to/video.mp4 --query "How many cranes on site?"
    python run_pipeline.py --input /path/to/frames_dir/
    python run_pipeline.py  # uses USER_QUERY from .env

Optional flags:
    --run-id    custom run ID (default: timestamp)
    --no-scene  skip scene understanding (Phase 3)
    --no-report skip report generation
    --work-dir  output root (default: $WORK_DIR or ./outputs)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_pipeline")


def main() -> int:
    parser = argparse.ArgumentParser(description="Spatial GPT end-to-end pipeline")
    parser.add_argument("--input", "-i", type=Path, default=None,
                        help="Path to video file (mp4/mov) or directory of 360 images")
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Natural language query (overrides USER_QUERY in .env)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Custom run ID (default: timestamp)")
    parser.add_argument("--no-scene", action="store_true",
                        help="Skip scene understanding (Phase 3)")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip report generation")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="Output root directory")
    args = parser.parse_args()

    work_dir = args.work_dir or Path(os.getenv("WORK_DIR", "outputs"))
    run_id = args.run_id or f"run_{int(time.time() * 1000)}"
    run_dir = work_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = args.input
    if input_path is None:
        input_env = os.getenv("INPUT_PATH", "").strip()
        if not input_env:
            logger.error("Provide --input or set INPUT_PATH in .env")
            return 1
        input_path = Path(input_env)

    if not input_path.exists():
        logger.error("Input path does not exist: %s", input_path)
        return 1

    query = args.query or os.getenv("USER_QUERY", "").strip()
    if not query:
        logger.error("Provide --query or set USER_QUERY in .env")
        return 1

    logger.info("=== Spatial GPT Pipeline ===")
    logger.info("Run ID   : %s", run_id)
    logger.info("Input    : %s", input_path)
    logger.info("Query    : %s", query)
    logger.info("Run dir  : %s", run_dir)

    # ── Phase 0 + 1 + 2: Detection pipeline ──────────────────────────────────
    from pipeline.orchestrator import run_pipeline

    def _progress(stage: str, pct: int, msg: str):
        print(f"  [{pct:3d}%] [{stage}] {msg}", flush=True)

    result = run_pipeline(
        input_path=input_path,
        run_dir=run_dir,
        user_query=query,
        progress_cb=_progress,
    )

    totals = result.get("instances", {}).get("totals", {})
    print(f"\n✓ Phase 2 complete: {totals.get('instances', 0)} instances tracked")
    print(f"  By category: {json.dumps(totals.get('by_category', {}))}")

    if args.no_scene:
        logger.info("Skipping scene understanding (--no-scene)")
        return 0

    # ── Phase 3: Scene understanding ─────────────────────────────────────────
    print("\n--- Phase 3: Scene Understanding ---")
    from scene_understanding.stella_runner import run_stella
    from scene_understanding.trajectory_sampler import sample_trajectory
    from scene_understanding.frame_analyzer import analyse_all_stations
    from scene_understanding.site_synthesizer import synthesise_site_report

    scene_dir = run_dir / "scene"
    frames_dir = run_dir / "frames"

    print("  Running StellaVSLAM...", flush=True)
    video_path = Path(args.input) if Path(args.input).is_file() else None
    trajectory = run_stella(
        frames_dir,
        scene_dir / "stella_output",
        video_path=video_path,
    )

    n_stations = int(os.getenv("SCENE_SAMPLE_FRAMES", "20"))
    print(f"  Sampling {n_stations} stations...", flush=True)
    stations = sample_trajectory(trajectory, frames_dir, n_stations=n_stations)

    print(f"  Analysing {len(stations)} stations with Gemini...", flush=True)
    station_analyses = analyse_all_stations(stations)
    (scene_dir / "frame_analyses.json").parent.mkdir(parents=True, exist_ok=True)
    (scene_dir / "frame_analyses.json").write_text(json.dumps(station_analyses, indent=2))

    print("  Synthesising site report...", flush=True)
    synthesis = synthesise_site_report(station_analyses)
    (scene_dir / "site_synthesis.json").write_text(json.dumps(synthesis, indent=2))

    print(f"\n✓ Phase 3 complete: {synthesis.get('n_stations')} stations, "
          f"coverage={synthesis.get('coverage_fraction', 0):.0%}")

    if args.no_report:
        logger.info("Skipping report generation (--no-report)")
        return 0

    # ── Report generation ─────────────────────────────────────────────────────
    print("\n--- Report Generation ---")
    from report.evidence_crops import generate_station_evidence
    from report.html_report import generate_html_report
    from report.pdf_report import generate_pdf

    evidence_dir = run_dir / "evidence"
    hf_token = os.getenv("HF_TOKEN", "")

    print("  Generating station evidence crops...", flush=True)
    for analysis in station_analyses:
        if analysis.get("error"):
            continue
        sid = analysis["station_id"]
        fp = frames_dir / analysis["frame_name"]
        generate_station_evidence(sid, fp, analysis.get("bboxes") or [], evidence_dir / sid, hf_token=hf_token)

    report_meta = {
        "run_id": run_dir.name,
        "total_frames": result.get("total_frames"),
        "stella_source": trajectory.get("source"),
    }

    print("  Rendering HTML report...", flush=True)
    html_path = generate_html_report(
        report_meta, station_analyses, synthesis, run_dir, evidence_dir=evidence_dir
    )

    print("  Rendering PDF...", flush=True)
    try:
        pdf_path = generate_pdf(
            html_path,
            run_dir=run_dir,
            station_analyses=station_analyses,
            site_synthesis=synthesis,
            run_result=report_meta,
            evidence_dir=evidence_dir,
            include_instances=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF generation failed: %s", exc)
        pdf_path = None

    print(f"\n✓ Report written:")
    print(f"  HTML: {html_path}")
    print(f"  PDF:  {pdf_path or '(unavailable — install reportlab)'}")
    print(f"\nAll outputs: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
