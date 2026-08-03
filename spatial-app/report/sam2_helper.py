"""Lazy SAM2 box-prompted segmentation helper (optional; USE_SAM2=true)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

_PREDICTOR = None


def _get_predictor(hf_token: str = ""):
    global _PREDICTOR
    if _PREDICTOR is not None:
        return _PREDICTOR

    import os

    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_name = "configs/sam2/sam2_hiera_b+.yaml"
    try:
        ckpt_path = hf_hub_download(
            repo_id="facebook/sam2-hiera-base-plus",
            filename="sam2_hiera_base_plus.pt",
            token=token,
            local_files_only=True,
        )
    except Exception:  # noqa: BLE001
        ckpt_path = hf_hub_download(
            repo_id="facebook/sam2-hiera-base-plus",
            filename="sam2_hiera_base_plus.pt",
            token=token,
        )
    model = build_sam2(cfg_name, ckpt_path, device=device)
    _PREDICTOR = SAM2ImagePredictor(model)
    return _PREDICTOR


def segment_boxes(
    image: "Image.Image",
    boxes_px: list[list[int]],
    *,
    hf_token: str = "",
) -> list[np.ndarray]:
    """
    Segment regions from axis-aligned boxes [x1, y1, x2, y2] in pixel coords.
    Returns one boolean mask (H, W) per box. Non-fatal on any failure.
    """
    if not boxes_px:
        return []

    import os

    if os.getenv("USE_SAM2", "true").strip().lower() not in {"1", "true", "yes"}:
        return []

    import torch

    try:
        predictor = _get_predictor(hf_token)
    except Exception as exc:  # noqa: BLE001
        import warnings
        warnings.warn(f"SAM2 load failed: {exc}. Masks will be skipped.")
        return []

    arr = np.array(image.convert("RGB"))
    with torch.inference_mode():
        predictor.set_image(arr)
        masks_out: list[np.ndarray] = []
        for box in boxes_px:
            x1, y1, x2, y2 = box
            box_np = np.array([x1, y1, x2, y2], dtype=np.float32)
            masks, _, _ = predictor.predict(box=box_np[None, :], multimask_output=False)
            masks_out.append(masks[0].astype(bool))
    return masks_out
