"""EDM dense matcher for equirectangular frame pairs (CVPR 2025)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pipeline.edm.edm_transforms import get_tuple_transform_ops

logger = logging.getLogger(__name__)

EDM_H, EDM_W = 320, 640


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def resolve_edm_checkpoint() -> Path:
    raw = (os.getenv("EDM_CHECKPOINT") or "").strip()
    if raw:
        return Path(raw)
    candidates = [
        Path(__file__).resolve().parent / "model.pt",
        Path("/models/edm/model.pt"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def norm_to_pix(xn: float, yn: float, H: int, W: int) -> tuple[float, float]:
    return (xn + 1) * 0.5 * (W - 1), (yn + 1) * 0.5 * (H - 1)


class EDMMatcher:
    """Thread-safe TorchScript EDM wrapper (DK_erp=True)."""

    def __init__(self, checkpoint: str | Path | None = None):
        ckpt = Path(checkpoint) if checkpoint else resolve_edm_checkpoint()
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"EDM checkpoint not found: {ckpt}. "
                "Set EDM_CHECKPOINT or place model.pt under pipeline/edm/."
            )
        prefer = (os.getenv("EDM_DEVICE") or "").strip().lower()
        if prefer in {"cuda", "gpu"}:
            if not torch.cuda.is_available():
                logger.warning(
                    "EDM_DEVICE=%s requested, but CUDA is unavailable; falling back to CPU.",
                    prefer,
                )
                self.device = torch.device("cpu")
            else:
                self.device = torch.device("cuda")
        elif prefer in {"cpu"}:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            logger.warning(
                "EDM running on CPU (slow). Set EDM_DEVICE=cuda with a CUDA PyTorch env."
            )
        self.model = torch.jit.load(str(ckpt), map_location=self.device)
        self.model.eval()
        self.transform = get_tuple_transform_ops(resize=(EDM_H, EDM_W), normalize=True)
        self._lock = threading.Lock()
        logger.info("EDM loaded checkpoint=%s device=%s", ckpt, self.device)

    @torch.inference_mode()
    def match(self, path_a: Path, path_b: Path) -> tuple[np.ndarray, np.ndarray]:
        """Return A->B warp (H,W,4) and certainty (H,W) at EDM resolution."""
        with self._lock:
            im1 = Image.open(path_a).convert("RGB").resize((EDM_W, EDM_H))
            im2 = Image.open(path_b).convert("RGB").resize((EDM_W, EDM_H))
            q, s = self.transform((im1, im2))
            warp, certainty = self.model.match(
                q[None].to(self.device),
                s[None].to(self.device),
                device=self.device,
                DK_erp=True,
            )
            warp_ab = warp[:, :EDM_W].detach().float().cpu().numpy()
            cert = certainty[:, :EDM_W].detach().float().cpu().numpy()
            return warp_ab, cert


def project_point(
    warp_ab: np.ndarray,
    cert: np.ndarray,
    x: float,
    y: float,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[float, float, float]:
    xs = x * (EDM_W / max(1, src_w))
    ys = y * (EDM_H / max(1, src_h))
    xi = int(np.clip(round(xs), 0, EDM_W - 1))
    yi = int(np.clip(round(ys), 0, EDM_H - 1))
    _x1n, _y1n, x2n, y2n = warp_ab[yi, xi]
    c = float(cert[yi, xi])
    x2, y2 = norm_to_pix(x2n, y2n, EDM_H, EDM_W)
    xd = x2 * (dst_w / EDM_W)
    yd = y2 * (dst_h / EDM_H)
    return xd, yd, c


def project_bbox(
    warp_ab: np.ndarray,
    cert: np.ndarray,
    bbox: list[float] | list[int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[list[float], float]:
    """Project bbox via center warp; keep original box size (stable on ERP)."""
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(1.0, float(x2) - float(x1)), max(1.0, float(y2) - float(y1))
    px, py, c = project_point(warp_ab, cert, cx, cy, src_w, src_h, dst_w, dst_h)
    out = [
        float(px - 0.5 * bw),
        float(py - 0.5 * bh),
        float(px + 0.5 * bw),
        float(py + 0.5 * bh),
    ]
    return out, float(c)


def default_iou_thresh() -> float:
    return _env_float("EDM_IOU_THRESH", 0.05)


def default_center_thresh() -> float:
    return _env_float("EDM_CENTER_THRESH", 0.2)


def default_cert_thresh() -> float:
    return _env_float("EDM_CERT_THRESH", 0.02)
