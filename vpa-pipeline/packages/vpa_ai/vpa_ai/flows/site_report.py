"""Flow 1: site-wide change report from interval-sampled matched pairs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from vpa_ai.config import Settings
from vpa_ai.flows.pair_vqa import pair_image_info, run_pair_vqa
from vpa_ai.gemini.client import GeminiClient
from vpa_ai.io.enrich_trajectory import enrich_pairs, pairs_to_json
from vpa_ai.io.load_matching import load_aligned_pairs, load_bundle
from vpa_ai.io.report_context import (
    build_site_metadata,
    build_units_disclaimer,
    filter_pipeline_stats_for_report,
    load_pipeline_summary,
)
from vpa_ai.io.storage import ensure_ai_dirs, write_json, write_model
from vpa_ai.models.matched_pair import MatchedPairWithTrajectory
from vpa_ai.models.vqa_result import PairVqaResult, SiteReportResult
from vpa_ai.sampling.interval_sampler import sample_pairs_evenly
from vpa_ai.viz.evidence_crops import generate_evidence
from vpa_ai.viz.html_report import generate_html_report
from vpa_ai.viz.pair_stack import render_sampled_pair_stacks
from vpa_ai.viz.trajectory_map import plot_trajectory_map


def _pair_image_info(pair: MatchedPairWithTrajectory, bundle: dict[str, Any]) -> dict[str, Any]:
    return pair_image_info(pair, bundle)


def prepare_enriched_pairs(settings: Settings) -> tuple[dict[str, Any], list[MatchedPairWithTrajectory]]:
    bundle = load_bundle(settings)
    raw = load_aligned_pairs(settings)
    enriched = enrich_pairs(raw, bundle, settings.conf_pair_min)
    ai = ensure_ai_dirs(settings.output_root)
    write_json(settings.output_root / "step3_aligned_pairs_enriched.json", pairs_to_json(enriched))
    map_path = settings.figures_dir() / "trajectory_matched_pairs_map.png"
    plot_trajectory_map(bundle, enriched, map_path)
    station_ply = settings.figures_dir() / "matched_pair_station_trajectory.ply"
    print(f"Station spheres: docker compose run --rm matching python -m matching.export_pair_stations --run-dir {settings.output_root}")
    print(f"  -> {station_ply} (after export)")
    return bundle, enriched


def run_site_report(settings: Settings) -> SiteReportResult:
    settings.require_api_key()
    bundle, enriched = prepare_enriched_pairs(settings)
    sampled = sample_pairs_evenly(enriched, settings.target_site_pairs)
    sampled_pairs = [_pair_image_info(pair, bundle) for pair in sampled]
    ai = ensure_ai_dirs(settings.output_root)
    sampled_pairs = render_sampled_pair_stacks(
        sampled_pairs,
        ai / "pair_renders",
        panel_width=settings.image_max_side,
    )

    pipeline_summary = load_pipeline_summary(settings.output_root)
    pipeline_stats = filter_pipeline_stats_for_report(pipeline_summary)
    pipeline_stats["n_pairs_sampled"] = len(sampled)
    pipeline_stats["n_pairs_confident_enriched"] = len(enriched)
    site_metadata = build_site_metadata(settings)
    units_disclaimer = build_units_disclaimer()

    manifest = {
        "target_site_pairs": settings.target_site_pairs,
        "conf_pair_min": settings.conf_pair_min,
        "n_confident_total": len(enriched),
        "n_sampled": len(sampled),
        "pair_ids": [p.pair_id for p in sampled],
        "sampled_pairs": sampled_pairs,
        "site_metadata": site_metadata,
        "pipeline_stats": pipeline_stats,
    }
    write_json(ai / "site_sample_manifest.json", manifest)

    client = GeminiClient(settings)
    pair_results: list[dict[str, Any]] = []
    vqa_models: list[PairVqaResult] = []

    for pair, image_info in zip(sampled, sampled_pairs, strict=True):
        vqa = run_pair_vqa(settings, pair, bundle, persist=True)
        vqa_models.append(vqa)
        pair_results.append(
            vqa.model_dump(exclude={"run1_image", "run2_image", "raw_text", "bboxes"})
        )

    markdown = client.synthesize_site_report(
        pair_results,
        n_pairs=len(sampled),
        site_metadata=site_metadata,
        pipeline_stats=pipeline_stats,
        units_disclaimer=units_disclaimer,
    )
    result = SiteReportResult(
        executive_summary=_extract_section(markdown, "Summary of activities")
        or _extract_section(markdown, "Executive summary"),
        sampled_pairs=sampled_pairs,
        sections=[{"pair_id": p.pair_id, "vqa": p.model_dump()} for p in vqa_models],
        cross_cutting_themes=[],
        coverage_note=_extract_section(markdown, "Coverage and methodology"),
        markdown=markdown,
        model=settings.gemini_model,
        n_pairs_sampled=len(sampled),
        site_metadata=site_metadata,
        pipeline_stats=pipeline_stats,
    )
    (ai / "site_change_report.md").write_text(markdown, encoding="utf-8")
    write_model(ai / "site_change_report.json", result)

    evidence_map = generate_evidence(vqa_models, ai / "evidence", settings)
    generate_html_report(result, vqa_models, evidence_map, ai / "site_change_report.html", settings)
    try:
        from vpa_ai.viz.pdf_report import generate_pdf_report

        pdf_path = generate_pdf_report(ai, mask_alpha=0.75)
        print(f"PDF report -> {pdf_path}")
    except Exception as exc:  # noqa: BLE001 — HTML report remains usable if PDF deps fail
        print(f"[warn] PDF export skipped: {exc}")
    return result


def _extract_section(md: str, heading: str) -> str:
    pattern = rf"##\s*{re.escape(heading)}\s*\n(.*?)(?=\n##|\Z)"
    m = re.search(pattern, md, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else ""
