"""Runtime configuration from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _load_dotenv() -> None:
    """Load .env from common locations (compose mounts, package dir, CWD)."""
    candidates = [
        Path(os.environ["VPA_ENV_FILE"]) if os.environ.get("VPA_ENV_FILE") else None,
        Path("/data/.env"),
        Path(__file__).resolve().parents[2] / ".env",  # packages/vpa_ai/.env
        Path(__file__).resolve().parents[3] / ".env",  # vpa-pipeline/.env
        Path.cwd() / ".env",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            load_dotenv(path, override=False)
            return
    load_dotenv(override=False)


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    output_root: Path
    site_root: Path
    target_site_pairs: int
    conf_pair_min: float
    image_max_side: int
    stella_export: Path | None
    project_name: str
    site_location: str
    report_author: str
    scan1_label: str
    scan2_label: str
    use_sam2: bool
    hf_token: str
    agent_model: str
    agent_max_iterations: int

    @classmethod
    def from_env(cls, site_root: Path | None = None) -> Settings:
        site_root = (site_root or Path.cwd()).resolve()
        default_out = Path(os.environ.get("VPA_OUTPUT_ROOT", site_root))
        # Prefer explicit VPA_OUTPUT_ROOT; else site_root itself (run_dir) or legacy outputs-no-dtw
        if "VPA_OUTPUT_ROOT" in os.environ:
            output_root = Path(os.environ["VPA_OUTPUT_ROOT"]).resolve()
        elif (site_root / "step3_aligned_pairs.json").exists() or (site_root / "stella").is_dir():
            output_root = site_root
        else:
            output_root = (site_root / "outputs-no-dtw").resolve()
            if not output_root.exists():
                output_root = default_out.resolve()
        stella = os.environ.get("STELLA_EXPORT")
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
            output_root=output_root,
            site_root=site_root,
            target_site_pairs=int(os.environ.get("TARGET_SITE_PAIRS", "6")),
            conf_pair_min=float(os.environ.get("CONF_PAIR_MIN", "0.35")),
            image_max_side=int(os.environ.get("IMAGE_MAX_SIDE", "1024")),
            stella_export=Path(stella).resolve() if stella else None,
            project_name=os.environ.get("PROJECT_NAME", "Maaksons construction site"),
            site_location=os.environ.get("SITE_LOCATION", os.environ.get("SITE_NAME", "Site walk capture")),
            report_author=os.environ.get("REPORT_AUTHOR", "VPA automated report"),
            scan1_label=os.environ.get("SCAN1_LABEL", "Earlier walk (scan1)"),
            scan2_label=os.environ.get("SCAN2_LABEL", "Later walk (scan2)"),
            use_sam2=os.environ.get("USE_SAM2", "true").lower() in ("1", "true", "yes"),
            hf_token=os.environ.get("HF_TOKEN", ""),
            agent_model=os.environ.get("AGENT_MODEL", os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")),
            agent_max_iterations=int(os.environ.get("AGENT_MAX_ITERATIONS", "6")),
        )

    def ai_dir(self) -> Path:
        return self.output_root / "ai"

    def figures_dir(self) -> Path:
        return self.output_root / "figures"

    def require_api_key(self) -> None:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export it or add to .env in the site directory."
            )
