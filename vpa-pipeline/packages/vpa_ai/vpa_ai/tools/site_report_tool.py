"""Tool 1: full site report generation."""

from __future__ import annotations

from vpa_ai.config import Settings
from vpa_ai.flows.site_report import run_site_report
from vpa_ai.tools.schemas import SiteReportToolResult, ToolResult


def execute_site_report_tool(settings: Settings) -> ToolResult:
    try:
        result = run_site_report(settings)
        ai = settings.ai_dir()
        payload = SiteReportToolResult(
            n_pairs_sampled=result.n_pairs_sampled,
            markdown_path=str(ai / "site_change_report.md"),
            html_path=str(ai / "site_change_report.html"),
            manifest_path=str(ai / "site_sample_manifest.json"),
            pair_ids=[p.get("pair_id", "") for p in result.sampled_pairs],
        )
        return ToolResult(
            tool="generate_site_report",
            status="ok",
            message=f"Site report generated for {result.n_pairs_sampled} sampled pairs.",
            data=payload.to_tool_dict(),
        )
    except Exception as exc:
        return ToolResult(
            tool="generate_site_report",
            status="error",
            message=str(exc),
        )
