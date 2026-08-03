"""
Phase 1 — SigLIP Frame Retrieval.

Embeds equirectangular frames as 4 perspective face crops, stores L2-normalised
embeddings in a cache, then returns top-K frames ranked by cosine similarity to
the target object's text description.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Benchmark winner: ViT-SO400M-14-SigLIP-384 (mAP 0.7397 vs CLIP 0.6685)
DEFAULT_MODEL = "ViT-SO400M-14-SigLIP-384"
DEFAULT_PRETRAINED = "webli"
DEFAULT_YAWS = [0, 90, 180, 270]
DEFAULT_HFOV = 90.0
DEFAULT_PITCH = 0.0
DEFAULT_FACE_SIZE = 384


def _equirect_to_perspective(
    equirect_bgr: np.ndarray,
    *,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    hfov_deg: float = 90.0,
    out_size: int = 384,
) -> np.ndarray:
    """Sample a perspective view from an equirectangular BGR image."""
    h, w = equirect_bgr.shape[:2]
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    hfov = np.deg2rad(hfov_deg)
    f = 0.5 * out_size / np.tan(0.5 * hfov)

    xs = np.arange(out_size, dtype=np.float64) + 0.5
    ys = np.arange(out_size, dtype=np.float64) + 0.5
    u, v = np.meshgrid(xs, ys)
    x = (u - out_size * 0.5) / f
    y = (v - out_size * 0.5) / f
    z = np.ones_like(x)
    norm = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / norm, y / norm, z / norm

    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    y1 = cp * y - sp * z
    z1 = sp * y + cp * z
    x1 = x
    x2 = cy * x1 + sy * z1
    y2 = y1
    z2 = -sy * x1 + cy * z1

    lon = np.arctan2(x2, z2)
    lat = -np.arcsin(np.clip(y2, -1.0, 1.0))
    src_u = w * (0.5 + lon / (2.0 * np.pi))
    src_v = h * (0.5 - lat / np.pi)
    map_x = src_u.astype(np.float32)
    map_y = src_v.astype(np.float32)
    return cv2.remap(equirect_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _crop_faces(
    image_path: Path,
    crops_dir: Path,
    *,
    yaws: list[int] = DEFAULT_YAWS,
    hfov_deg: float = DEFAULT_HFOV,
    pitch_deg: float = DEFAULT_PITCH,
    face_size: int = DEFAULT_FACE_SIZE,
    force: bool = False,
) -> list[Path]:
    """Crop 4 perspective faces from an equirectangular image and cache them."""
    stem_dir = crops_dir / image_path.stem
    stem_dir.mkdir(parents=True, exist_ok=True)
    face_paths: list[Path] = []
    needed: list[tuple[int, Path]] = []
    for yaw in yaws:
        p = stem_dir / f"yaw_{int(yaw)}.jpg"
        face_paths.append(p)
        if force or not p.exists():
            needed.append((yaw, p))

    if needed:
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            logger.warning("Failed to read image: %s", image_path)
            return face_paths
        for yaw, out_path in needed:
            face = _equirect_to_perspective(bgr, yaw_deg=float(yaw), pitch_deg=pitch_deg,
                                             hfov_deg=hfov_deg, out_size=face_size)
            cv2.imwrite(str(out_path), face, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    return face_paths


@dataclass
class RetrievalHit:
    frame_name: str
    frame_path: Path
    score: float
    best_yaw_deg: int
    frame_index: int


class SigLIPRetriever:
    """
    SigLIP-based frame retriever for equirectangular 360° images.

    Usage:
        retriever = SigLIPRetriever(cache_dir=run_dir / "siglip_cache")
        retriever.build_index(all_frames)
        hits = retriever.retrieve("Large yellow mobile crane", top_k=30)
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        model_name: str | None = None,
        pretrained: str | None = None,
        device: str | None = None,
        yaws: list[int] | None = None,
        hfov_deg: float = DEFAULT_HFOV,
        face_size: int = DEFAULT_FACE_SIZE,
        batch_size: int = 16,
    ):
        self.cache_dir = cache_dir
        self.crops_dir = cache_dir / "crops"
        self.emb_path = cache_dir / "siglip_embeddings.npz"
        self.model_name = model_name or os.getenv("SIGLIP_MODEL", DEFAULT_MODEL)
        self.pretrained = pretrained or DEFAULT_PRETRAINED
        self.device_str = device or os.getenv("SIGLIP_DEVICE", "cuda" if _cuda_available() else "cpu")
        self.yaws = yaws or DEFAULT_YAWS
        self.hfov_deg = hfov_deg
        self.face_size = face_size
        self.batch_size = batch_size
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._pack: dict[str, Any] | None = None

    def _load_model(self):
        if self._model is not None:
            return
        import open_clip
        import torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained
        )
        tokenizer = open_clip.get_tokenizer(self.model_name)
        self._model = model.to(self.device_str).eval()
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        logger.info("SigLIP model loaded: %s/%s on %s", self.model_name, self.pretrained, self.device_str)

    def build_index(self, frames: list[Any], *, force: bool = False) -> None:
        """
        Build or load the face-embedding index for the given frames.

        frames: list of FrameInfo objects (must have .path and .name attributes)
        """
        if not force and self.emb_path.exists():
            logger.info("SigLIP index cache found, loading: %s", self.emb_path)
            self._pack = _load_npz(self.emb_path)
            return

        self._load_model()
        import torch

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Building SigLIP index for %d frames...", len(frames))
        frame_names: list[str] = []
        face_paths_all: list[Path] = []
        face_to_kf: list[int] = []

        for ki, frame in enumerate(frames):
            frame_names.append(frame.name)
            fps = _crop_faces(
                frame.path, self.crops_dir,
                yaws=self.yaws, hfov_deg=self.hfov_deg, face_size=self.face_size,
            )
            for fp in fps:
                face_paths_all.append(fp)
                face_to_kf.append(ki)

        face_emb = self._embed_images(face_paths_all)

        # Pool faces → per-keyframe mean embedding (for diagnostics; retrieval uses per-face max)
        n_kf = len(frame_names)
        dim = face_emb.shape[1]
        kf_emb = np.zeros((n_kf, dim), dtype=np.float32)
        counts = np.zeros(n_kf, dtype=np.int32)
        for i, ki in enumerate(face_to_kf):
            kf_emb[ki] += face_emb[i]
            counts[ki] += 1
        counts = np.maximum(counts, 1)
        kf_emb = kf_emb / counts[:, None]
        norms = np.linalg.norm(kf_emb, axis=1, keepdims=True)
        kf_emb = kf_emb / np.maximum(norms, 1e-12)

        np.savez_compressed(
            self.emb_path,
            keyframe_names=np.array(frame_names),
            face_embeddings=face_emb.astype(np.float32),
            face_to_keyframe=np.array(face_to_kf, dtype=np.int32),
            keyframe_embeddings=kf_emb.astype(np.float32),
            yaws=np.array(self.yaws, dtype=np.int32),
            frame_paths=np.array([str(f.path) for f in frames]),
        )
        self._pack = _load_npz(self.emb_path)
        logger.info("SigLIP index built: %d faces for %d frames → %s", len(face_paths_all), n_kf, self.emb_path)

    def _embed_images(self, paths: list[Path]) -> np.ndarray:
        import torch
        feats: list[np.ndarray] = []
        for i in range(0, len(paths), self.batch_size):
            batch_paths = paths[i: i + self.batch_size]
            images = []
            for p in batch_paths:
                if p.exists():
                    try:
                        img = Image.open(p).convert("RGB")
                        images.append(self._preprocess(img))
                    except Exception:  # noqa: BLE001
                        images.append(self._preprocess(Image.new("RGB", (self.face_size, self.face_size))))
                else:
                    images.append(self._preprocess(Image.new("RGB", (self.face_size, self.face_size))))
            x = torch.stack(images, dim=0).to(self.device_str)
            with torch.amp.autocast("cuda", enabled=self.device_str.startswith("cuda")):
                f = self._model.encode_image(x)
                f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    def retrieve(
        self,
        query_text: str,
        *,
        top_k: int | None = None,
        frames: list[Any] | None = None,
    ) -> list[RetrievalHit]:
        """
        Rank frames by cosine similarity to query_text; return top-K hits.

        frames must be the same list passed to build_index (used to get Path objects).
        """
        if self._pack is None:
            raise RuntimeError("Call build_index() before retrieve().")

        k = top_k or int(os.getenv("RETRIEVAL_TOP_K", "30"))
        text_emb = self._embed_text(query_text)
        ranked = _rank_keyframes(self._pack, text_emb, self.yaws)

        # Build path lookup from pack (never use `ndarray or []` — numpy truthiness crashes)
        stored_paths = list(self._pack["frame_paths"]) if "frame_paths" in self._pack else []
        frame_names = [str(n) for n in (self._pack["keyframe_names"] if "keyframe_names" in self._pack else [])]
        path_by_name = {name: Path(str(p)) for name, p in zip(frame_names, stored_paths)}

        hits: list[RetrievalHit] = []
        for name, score, yaw, _ in ranked[:k]:
            fp = path_by_name.get(name, Path(name))
            try:
                idx = frame_names.index(name)
            except ValueError:
                idx = 0
            hits.append(RetrievalHit(
                frame_name=name, frame_path=fp,
                score=float(score), best_yaw_deg=int(yaw), frame_index=idx,
            ))

        logger.info("Retrieved top-%d for query=%r; top score=%.4f", k, query_text[:60], hits[0].score if hits else 0.0)
        return hits

    def _embed_text(self, text: str) -> np.ndarray:
        import torch
        self._load_model()
        tokens = self._tokenizer([text]).to(self.device_str)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self.device_str.startswith("cuda")):
            f = self._model.encode_text(tokens)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy().reshape(-1)


# ─── helpers ──────────────────────────────────────────────────────────────────

def _load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    out: dict[str, Any] = {}
    for k in data.files:
        arr = data[k]
        if arr.ndim == 0:
            out[k] = arr.tolist()
        elif k in {"keyframe_names", "frame_paths"}:
            out[k] = [str(x) for x in arr.tolist()]
        else:
            out[k] = arr
    return out


def _rank_keyframes(pack: dict[str, Any], text_emb: np.ndarray, yaws: list[int]) -> list[tuple[str, float, int, int]]:
    """Return [(image_name, score, best_yaw_deg, best_face_idx)] sorted desc."""
    names = [str(n) for n in pack["keyframe_names"]]
    face_emb = np.asarray(pack["face_embeddings"], dtype=np.float32)
    face_to_kf = [int(x) for x in pack["face_to_keyframe"]]
    n_yaws = len(yaws)
    n_kf = len(names)

    t = np.asarray(text_emb, dtype=np.float32).reshape(-1)
    sims = face_emb @ t
    sims = np.asarray(sims, dtype=np.float32).reshape(-1)
    scores = np.full(n_kf, -np.inf, dtype=np.float32)
    best_face = np.full(n_kf, -1, dtype=np.int32)
    for fi, ki in enumerate(face_to_kf):
        s = float(sims[fi])
        if s > float(scores[ki]):
            scores[ki] = s
            best_face[ki] = fi
    scores[~np.isfinite(scores)] = 0.0

    order = np.argsort(-scores, kind="mergesort")
    out: list[tuple[str, float, int, int]] = []
    for ki in order:
        ki = int(ki)
        fi = int(best_face[ki])
        yaw = 0
        if fi >= 0 and n_yaws:
            slot = fi - ki * n_yaws
            yaw = int(yaws[slot % n_yaws]) if 0 <= slot < n_yaws else int(yaws[fi % n_yaws])
        out.append((names[ki], float(scores[ki]), yaw, fi))
    return out


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


try:
    import torch
    SigLIPRetriever._embed_images = torch.inference_mode()(SigLIPRetriever._embed_images)
except (ImportError, AttributeError):
    pass
