"""Interactive CLI chat for the VPA agent."""

from __future__ import annotations

import json
from pathlib import Path

from vpa_common.process_log import ProcessLogger
from vpa_ai.agent.orchestrator import VpaAgentOrchestrator
from vpa_ai.agent.session import log_turn, new_session_id
from vpa_ai.config import Settings
from vpa_ai.io.enrich_trajectory import enrich_pairs
from vpa_ai.io.load_matching import load_aligned_pairs, load_bundle
from vpa_ai.sampling.interval_sampler import sample_pairs_evenly


HELP_TEXT = """
Commands:
  /help     Show this help
  /pairs    List confident matched pairs
  /reset    Clear conversation context
  /exit     End chat safely

Supported intents:
  - Generate site progress report
  - Ask about one pair (requires pair_id)
  - Get visual evidence for one pair (requires pair_id)
"""


def _print_pairs(settings: Settings) -> None:
    enriched_path = settings.output_root / "step3_aligned_pairs_enriched.json"
    if enriched_path.exists():
        from vpa_ai.models.matched_pair import MatchedPairWithTrajectory

        enriched = [
            MatchedPairWithTrajectory.model_validate(d)
            for d in json.loads(enriched_path.read_text(encoding="utf-8"))
        ]
    else:
        bundle = load_bundle(settings)
        raw = load_aligned_pairs(settings)
        enriched = enrich_pairs(raw, bundle, settings.conf_pair_min)
    sampled = sample_pairs_evenly(enriched, settings.target_site_pairs)
    sample_ids = {p.pair_id for p in sampled}
    print(
        f"{'pair_id':<10} {'run1':>5} {'run2':>5} {'conf':>6} {'pose_d':>7}  "
        f"{'sample':<6} station_xyz"
    )
    for p in enriched[:50]:
        s = p.pose_station_xyz
        xyz = f"({s[0]:.1f}, {s[1]:.1f}, {s[2]:.1f})"
        pdist = f"{p.pose_dist_units:.3f}" if p.pose_dist_units is not None else "n/a"
        mark = "*" if p.pair_id in sample_ids else ""
        print(
            f"{p.pair_id:<10} {p.run1_index:>5} {p.run2_index:>5} "
            f"{p.combined:>6.3f} {pdist:>7}  {mark:<6} {xyz}"
        )
    if len(enriched) > 50:
        print(f"... and {len(enriched) - 50} more pairs")


def _log_timing_steps(
    plog: ProcessLogger,
    *,
    session_id: str,
    turn: int,
    timings: list[dict],
) -> None:
    for t in timings:
        fields = {
            "session_id": session_id,
            "turn": turn,
            "step": t.get("step"),
            "duration_ms": t.get("duration_ms"),
            "status": t.get("status", "ok"),
        }
        if t.get("detail"):
            fields["detail"] = t["detail"]
        plog.event("chat", "step", **{k: v for k, v in fields.items() if v is not None})
        for sub in t.get("substeps") or []:
            sub_fields = {
                "session_id": session_id,
                "turn": turn,
                "step": sub.get("step"),
                "duration_ms": sub.get("duration_ms"),
                "status": sub.get("status", "ok"),
            }
            if sub.get("detail"):
                sub_fields["detail"] = sub["detail"]
            plog.event(
                "chat",
                "step",
                **{k: v for k, v in sub_fields.items() if v is not None},
            )


def run_chat(settings: Settings) -> int:
    session_id = new_session_id()
    orchestrator = VpaAgentOrchestrator(settings)
    log_path = settings.ai_dir() / "agent_sessions" / f"{session_id}.jsonl"
    plog = ProcessLogger(Path(settings.output_root), Path(settings.output_root).name)

    print("VPA Agent chat")
    print(f"session_id: {session_id}")
    print(f"log: {log_path}")
    print(f"process log: {plog.log_path}")
    print("Type /help for commands. Use /exit to quit safely.\n")

    turn_n = 0
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            print("Chat ended. Session log preserved.")
            return 0
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input == "/pairs":
            _print_pairs(settings)
            continue
        if user_input == "/reset":
            orchestrator.reset()
            print("Conversation context cleared.")
            continue

        turn_n += 1
        q_short = user_input if len(user_input) <= 120 else user_input[:117] + "..."
        turn_token = plog.start(
            "chat",
            session_id=session_id,
            turn=turn_n,
            query=q_short,
        )

        print("agent> thinking...")
        try:
            turn = orchestrator.run_turn(user_input, session_id=session_id)
            _log_timing_steps(
                plog,
                session_id=session_id,
                turn=turn_n,
                timings=turn.timings,
            )
            end_status = "refused" if turn.refused else (turn.tool_status or "ok")
            plog.end(
                turn_token,
                status=end_status,
                duration_ms=turn.duration_ms,
                session_id=session_id,
                turn=turn_n,
            )
            log_turn(settings, turn)
        except Exception as exc:
            plog.end(turn_token, status="error", detail=str(exc)[:200])
            print(f"agent> error: {exc}")
            continue

        print(f"agent> {turn.assistant_message}")
        if turn.duration_ms:
            print(f"[duration: {turn.duration_ms} ms]")
        if turn.tool_used:
            print(f"[tool: {turn.tool_used} | status: {turn.tool_status}]")
            if turn.tool_data:
                preview = json.dumps(turn.tool_data, indent=2)
                if len(preview) > 1200:
                    preview = preview[:1200] + "\n..."
                print(preview)
