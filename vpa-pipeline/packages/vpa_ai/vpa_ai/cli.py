"""CLI for VPA AI change detection flows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from vpa_ai.agent.chat import run_chat
from vpa_ai.config import Settings
from vpa_ai.flows.point_query import create_ticket_from_query, run_point_query
from vpa_ai.flows.site_report import prepare_enriched_pairs, run_site_report
from vpa_ai.io.enrich_trajectory import enrich_pairs, pairs_to_json
from vpa_ai.io.load_matching import load_aligned_pairs, load_bundle
from vpa_ai.io.storage import write_json
from vpa_ai.sampling.interval_sampler import sample_pairs_evenly


def _settings_from_args(args: argparse.Namespace) -> Settings:
    # Prefer explicit site-root; else VPA_SITE_ROOT / VPA_OUTPUT_ROOT (run_dir); else CWD.
    if args.site_root:
        site_root = Path(args.site_root).resolve()
    elif os.environ.get("VPA_SITE_ROOT"):
        site_root = Path(os.environ["VPA_SITE_ROOT"]).resolve()
    elif os.environ.get("VPA_OUTPUT_ROOT"):
        site_root = Path(os.environ["VPA_OUTPUT_ROOT"]).resolve()
    else:
        site_root = Path.cwd().resolve()
    s = Settings.from_env(site_root=site_root)
    if args.output_root:
        return Settings(
            gemini_api_key=s.gemini_api_key,
            gemini_model=s.gemini_model,
            output_root=Path(args.output_root).resolve(),
            site_root=site_root,
            target_site_pairs=args.target_pairs or s.target_site_pairs,
            conf_pair_min=args.conf_min if args.conf_min is not None else s.conf_pair_min,
            image_max_side=s.image_max_side,
            stella_export=Path(args.stella_export).resolve() if args.stella_export else s.stella_export,
            project_name=s.project_name,
            site_location=s.site_location,
            report_author=s.report_author,
            scan1_label=s.scan1_label,
            scan2_label=s.scan2_label,
            use_sam2=s.use_sam2,
            hf_token=s.hf_token,
            agent_model=s.agent_model,
            agent_max_iterations=s.agent_max_iterations,
        )
    return s


def cmd_enrich(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    bundle, enriched = prepare_enriched_pairs(settings)
    print(f"Enriched {len(enriched)} confident pairs")
    print(f"  -> {settings.output_root / 'step3_aligned_pairs_enriched.json'}")
    print(f"  -> {settings.figures_dir() / 'trajectory_matched_pairs_map.png'}")
    print(f"  -> {settings.figures_dir() / 'matched_pair_station_trajectory.ply'} (after matching export)")
    return 0


def cmd_list_pairs(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    enriched_path = settings.output_root / "step3_aligned_pairs_enriched.json"
    if enriched_path.exists():
        import json

        from vpa_ai.models.matched_pair import MatchedPairWithTrajectory

        enriched = [MatchedPairWithTrajectory.model_validate(d) for d in json.loads(enriched_path.read_text())]
    else:
        bundle = load_bundle(settings)
        raw = load_aligned_pairs(settings)
        enriched = enrich_pairs(raw, bundle, settings.conf_pair_min)

    sampled = sample_pairs_evenly(enriched, settings.target_site_pairs)
    sample_ids = {p.pair_id for p in sampled}

    rows = []
    for p in enriched:
        rows.append(
            {
                "pair_id": p.pair_id,
                "run1_index": p.run1_index,
                "run2_index": p.run2_index,
                "walk_fraction": round(p.walk_fraction, 3),
                "pose_xy": [round(x, 3) for x in p.pose_xy],
                "combined": round(p.combined, 3),
                "site_sample": p.pair_id in sample_ids,
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'pair_id':<10} {'run1':>5} {'run2':>5} {'walk%':>6} {'pose_xy':<24} {'conf':>6} sample")
        for r in rows:
            print(
                f"{r['pair_id']:<10} {r['run1_index']:>5} {r['run2_index']:>5} "
                f"{r['walk_fraction']:>6.2f} {str(r['pose_xy']):<24} {r['combined']:>6.3f} "
                f"{'*' if r['site_sample'] else ''}"
            )
    return 0


def cmd_site_report(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    result = run_site_report(settings)
    print(f"Site report written ({result.n_pairs_sampled} pairs sampled)")
    print(f"  -> {settings.ai_dir() / 'site_change_report.md'}")
    print(f"  -> {settings.ai_dir() / 'site_sample_manifest.json'}")
    print(f"  -> {settings.ai_dir() / 'site_change_report.html'}")
    if result.sampled_pairs:
        print("\nSampled image pairs (local verification — not sent to Gemini):")
        for sp in result.sampled_pairs:
            letter = sp.get("pair_letter", "?")
            render = sp.get("render_image", "")
            print(
                f"  [{letter}] {sp['pair_id']}  run1[{sp['run1_index']}] {sp['run1_filename']}\n"
                f"           run2[{sp['run2_index']}] {sp['run2_filename']}"
            )
            if render:
                print(f"           render: {render}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    record, _timings = run_point_query(
        settings,
        question=args.question,
        pair_id=args.pair_id,
        run1_index=args.run1_index,
    )
    print(json.dumps(record.model_dump(), indent=2))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    return run_chat(settings)


def cmd_create_ticket(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    ticket = create_ticket_from_query(settings, args.query_id, severity=args.severity)
    print(json.dumps(ticket.model_dump(), indent=2))
    print(f"Ticket -> {settings.ai_dir() / 'tickets' / (ticket.ticket_id + '.json')}")
    return 0


def cmd_export_pdf(args: argparse.Namespace) -> int:
    from vpa_ai.viz.pdf_report import export_pdf_from_settings

    settings = _settings_from_args(args)
    out = export_pdf_from_settings(settings.output_root, mask_alpha=args.mask_opacity)
    print(f"PDF -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vpa-ai", description="Gemini VQA change detection for site VPA")
    p.add_argument("--site-root", help="two_scan_site directory (default: parent of py-package)")
    p.add_argument("--output-root", help="Pipeline outputs (default: outputs-no-dtw)")
    p.add_argument("--stella-export", help="Path to scan1_final Stella bundle")
    p.add_argument("--conf-min", type=float, help="Confidence threshold for matched pairs")
    p.add_argument("--target-pairs", type=int, help="Site report sample count (default 6)")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("enrich", help="Enrich pairs with trajectory + write map PNG")

    lp = sub.add_parser("list-pairs", help="List confident pairs for point queries")
    lp.add_argument("--json", action="store_true")

    sub.add_parser("site-report", help="Flow 1: sample pairs + Gemini VQA + site report")

    sub.add_parser("chat", help="Interactive VPA agent chat (3 approved tools)")

    q = sub.add_parser("query", help="Flow 2: targeted question on one matched pair")
    q.add_argument("--question", "-q", required=True)
    q.add_argument("--pair-id")
    q.add_argument("--run1-index", type=int)

    t = sub.add_parser("create-ticket", help="Create ticket JSON from a logged query")
    t.add_argument("--query-id", required=True)
    t.add_argument("--severity", type=int, default=3)

    pdf = sub.add_parser(
        "export-pdf",
        help="Export self-contained site report PDF (bboxes + masks baked in)",
    )
    pdf.add_argument(
        "--mask-opacity",
        type=float,
        default=0.75,
        help="Mask overlay opacity 0-1 (default 0.75)",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    from vpa_ai.net_dns import prefer_ipv4_dns

    prefer_ipv4_dns()
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "enrich": cmd_enrich,
        "list-pairs": cmd_list_pairs,
        "site-report": cmd_site_report,
        "chat": cmd_chat,
        "query": cmd_query,
        "create-ticket": cmd_create_ticket,
        "export-pdf": cmd_export_pdf,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
