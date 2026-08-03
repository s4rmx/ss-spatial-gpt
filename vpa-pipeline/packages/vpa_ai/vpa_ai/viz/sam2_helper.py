"""Lazy SAM2 box-prompted segmentation (optional; USE_SAM2=true)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

_PREDICTOR = None
_DEVICE = None


def _get_predictor(hf_token: str = ""):
    global _PREDICTOR, _DEVICE
    if _PREDICTOR is not None:
        return _PREDICTOR

    import os

    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from vpa_ai.net_dns import prefer_ipv4_dns

    prefer_ipv4_dns()

    # Avoid huggingface_hub.login() → whoami() (extra network round-trip that fails
    # under flaky Docker dual-stack DNS). Token is passed to hf_hub_download instead.
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _DEVICE = device

    # Hydra config must be package-relative (not absolute filesystem path).
    cfg_name = "configs/sam2/sam2_hiera_b+.yaml"
    try:
        ckpt_path = hf_hub_download(
            repo_id="facebook/sam2-hiera-base-plus",
            filename="sam2_hiera_base_plus.pt",
            token=token,
            local_files_only=True,
        )
    except Exception:
        ckpt_path = hf_hub_download(
            repo_id="facebook/sam2-hiera-base-plus",
            filename="sam2_hiera_base_plus.pt",
            token=token,
        )
    model = build_sam2(cfg_name, ckpt_path, device=device)
    _PREDICTOR = SAM2ImagePredictor(model)
    return _PREDICTOR


def segment_boxes(image: Image.Image, boxes_px: list[list[int]], *, hf_token: str = "") -> list[np.ndarray]:
    """
    Segment regions from axis-aligned boxes [x1, y1, x2, y2] in pixel coords.
    Returns one boolean mask (H, W) per box.
    """
    if not boxes_px:
        return []

    import torch

    predictor = _get_predictor(hf_token)
    arr = np.array(image.convert("RGB"))

    with torch.inference_mode():
        predictor.set_image(arr)
        masks_out: list[np.ndarray] = []
        for box in boxes_px:
            x1, y1, x2, y2 = box
            box_np = np.array([x1, y1, x2, y2], dtype=np.float32)
            masks, _, _ = predictor.predict(box=box_np[None, :], multimask_output=False)
            mask = masks[0].astype(bool)
            masks_out.append(mask)
    return masks_out
