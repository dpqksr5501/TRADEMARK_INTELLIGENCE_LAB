"""Pluggable, device-agnostic visual & multimodal encoders for trademark retrieval.

Replaces the legacy hardcoded 384d CPU-only DINOv2-Small pipeline with a dynamic-dimension
registry supporting:
- dinov2-small (Apache-2.0, 384d — legacy baseline)
- dinov2-base-reg (Apache-2.0, 768d — DINOv2 ViT-B/14 with register tokens)
- siglip2-base (Apache-2.0, 768d — multilingual text + image conceptual similarity)
- trademark-lora (Fine-tuned DINOv2-base-reg + LoRA + DualStatPool, 512d)

All encoders run identically on NVIDIA CUDA, AMD ROCm/HIP, or CPU via ml.runtime.select_device().
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..licenses import require_commercial_safe
from ..runtime import RuntimeInfo, amp_context, select_device
from .losses import DualStatPool, PlattCalibrator


def pad_to_square(image: Image.Image, max_side: int = 512) -> Image.Image:
    """Preserve aspect ratio of wide wordmarks/tall emblems instead of clipping via center-crop."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bg = tuple(int(v) for v in np.median(border, axis=0))
    side = max(rgb.size)
    # Add 8% breathing room so logos touching edges keep boundary context.
    padded_side = max(side, int(round(side * 1.08)))
    canvas = Image.new("RGB", (padded_side, padded_side), bg)
    canvas.paste(rgb, ((padded_side - rgb.width) // 2, (padded_side - rgb.height) // 2))
    return canvas


def l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


@dataclass(frozen=True)
class EncoderSpec:
    key: str
    hf_id: str
    embed_dim: int
    license_id: str
    supports_text: bool = False
    supports_patches: bool = True


ENCODER_SPECS: dict[str, EncoderSpec] = {
    "dinov2-small": EncoderSpec(
        key="dinov2-small",
        hf_id="facebook/dinov2-small",
        embed_dim=384,
        license_id="facebook/dinov2-small",
        supports_text=False,
        supports_patches=True,
    ),
    "dinov2-base-reg": EncoderSpec(
        key="dinov2-base-reg",
        hf_id="facebook/dinov2-with-registers-base",
        embed_dim=768,
        license_id="facebook/dinov2-with-registers-base",
        supports_text=False,
        supports_patches=True,
    ),
    "siglip2-base": EncoderSpec(
        key="siglip2-base",
        hf_id="google/siglip2-base-patch16-224",
        embed_dim=768,
        license_id="google/siglip2-base-patch16-224",
        supports_text=True,
        supports_patches=True,
    ),
}


class PluggableVisualEncoder:
    """Unified interface for frozen foundation models and LoRA metric-learning adapters."""

    def __init__(
        self,
        model_key: str,
        *,
        checkpoint_dir: Path | None = None,
        cache_dir: Path | None = None,
        device: str = "auto",
        single_item_batchnorm: bool = False,
    ):
        self.runtime: RuntimeInfo = select_device(device)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.calibrator = PlattCalibrator()
        self.single_item_batchnorm = single_item_batchnorm
        self.is_lora = model_key == "trademark-lora" or (
            self.checkpoint_dir is not None and (self.checkpoint_dir / "trademark_meta.json").exists()
        )

        if self.is_lora:
            if self.checkpoint_dir is None:
                raise ValueError("checkpoint_dir is required for trademark-lora.")
            meta = json.loads((self.checkpoint_dir / "trademark_meta.json").read_text(encoding="utf-8"))
            self.meta = meta
            base_key = meta["base_model_key"]
            self.spec = ENCODER_SPECS[base_key]
            require_commercial_safe(self.spec.license_id)
            self.embed_dim = int(meta["embed_dim"])
            self.version = f"trademark-lora:{base_key}:{meta.get('run_id', 'v1')}:d{self.embed_dim}"
            if single_item_batchnorm:
                self.version += ":eval-bn-v1"
            if "calibrator" in meta:
                self.calibrator = PlattCalibrator.from_dict(meta["calibrator"])
        else:
            if model_key not in ENCODER_SPECS:
                raise ValueError(f"Unknown encoder key: {model_key}. Choices: {list(ENCODER_SPECS)}")
            self.meta = {}
            self.spec = ENCODER_SPECS[model_key]
            require_commercial_safe(self.spec.license_id)
            self.embed_dim = self.spec.embed_dim
            self.version = f"{self.spec.key}:d{self.embed_dim}:aspect-pad-v2"

        self._processor = None
        self._model = None
        self._pool_head: DualStatPool | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        hf_source = self.spec.hf_id
        kwargs = {"cache_dir": self.cache_dir} if self.cache_dir else {}

        if self.spec.supports_text:
            self._processor = AutoProcessor.from_pretrained(hf_source, **kwargs)
            self._model = AutoModel.from_pretrained(hf_source, **kwargs)
        else:
            self._processor = AutoImageProcessor.from_pretrained(hf_source, **kwargs)
            self._model = AutoModel.from_pretrained(hf_source, **kwargs)

        if self.is_lora and self.checkpoint_dir is not None:
            from peft import PeftModel
            from safetensors.torch import load_file

            adapter_dir = self.checkpoint_dir / "lora_adapter"
            self._model = PeftModel.from_pretrained(self._model, str(adapter_dir))
            hidden = int(self._model.config.hidden_size)
            self._pool_head = DualStatPool(hidden, self.embed_dim, dropout=0.0,
                                           single_item_batchnorm=self.single_item_batchnorm)
            head_state = load_file(str(self.checkpoint_dir / "pool_head.safetensors"))
            self._pool_head.load_state_dict(head_state)
            self._pool_head.to(self.runtime.device).eval()

        self._model.to(self.runtime.device).eval()

    def _extract_tokens(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cls_or_global_token [B, D], spatial_patch_tokens [B, N, D])."""
        self._load()
        prepared = [pad_to_square(im) for im in images]
        if self.spec.supports_text:
            inputs = self._processor(images=prepared, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.runtime.device)
            with torch.inference_mode(), amp_context(self.runtime):
                vision_out = self._model.vision_model(pixel_values=pixel_values)
                pooled = self._model.get_image_features(pixel_values=pixel_values)
                patches = vision_out.last_hidden_state
            return pooled.float(), patches.float()

        inputs = self._processor(images=prepared, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.runtime.device)
        with torch.inference_mode(), amp_context(self.runtime):
            out = self._model(pixel_values=pixel_values)
            tokens = out.last_hidden_state
        num_registers = int(getattr(self._model.config, "num_register_tokens", 0))
        cls_tok = tokens[:, 0, :].float()
        patch_toks = tokens[:, 1 + num_registers :, :].float()
        return cls_tok, patch_toks

    def embed(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalized global embeddings of shape [N, self.embed_dim]."""
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        outputs = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            cls_tok, patch_toks = self._extract_tokens(chunk)
            if self._pool_head is not None:
                with torch.inference_mode():
                    vec = self._pool_head(cls_tok, patch_toks)
            elif self.spec.supports_text:
                vec = F.normalize(cls_tok, p=2, dim=-1)
            else:
                # For frozen DINOv2, combine CLS + foreground-weighted patch mean for better layout invariance.
                patch_mean = patch_toks.mean(dim=1)
                vec = F.normalize(0.65 * F.normalize(cls_tok, dim=-1) + 0.35 * F.normalize(patch_mean, dim=-1), dim=-1)
            outputs.append(vec.cpu().numpy().astype(np.float32))
        return l2_normalize_np(np.concatenate(outputs, axis=0))

    def embed_with_patches(self, images: Sequence[Image.Image], batch_size: int = 16) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return both global vectors [N, D] and spatial patch grids [H, W, D_patch] for Stage-2 MaxSim."""
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32), []
        vecs, grids = [], []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            cls_tok, patch_toks = self._extract_tokens(chunk)
            if self._pool_head is not None:
                with torch.inference_mode():
                    vec = self._pool_head(cls_tok, patch_toks)
            elif self.spec.supports_text:
                vec = F.normalize(cls_tok, p=2, dim=-1)
            else:
                patch_mean = patch_toks.mean(dim=1)
                vec = F.normalize(0.65 * F.normalize(cls_tok, dim=-1) + 0.35 * F.normalize(patch_mean, dim=-1), dim=-1)
            vecs.append(vec.cpu().numpy().astype(np.float32))
            p_np = patch_toks.cpu().numpy().astype(np.float32)
            n_patches = p_np.shape[1]
            side = int(round(math.sqrt(n_patches)))
            for row in p_np:
                if side * side == n_patches:
                    grids.append(row.reshape(side, side, -1))
                else:
                    grids.append(row.reshape(1, n_patches, -1))
        return l2_normalize_np(np.concatenate(vecs, axis=0)), grids

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Encode multilingual trademark text queries (supported by SigLIP 2 for conceptual search)."""
        if not self.spec.supports_text:
            raise NotImplementedError(f"Encoder {self.spec.key} does not support text encoding. Use siglip2-base.")
        self._load()
        inputs = self._processor(text=list(texts), padding="max_length", truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.runtime.device) for k, v in inputs.items()}
        with torch.inference_mode(), amp_context(self.runtime):
            feats = self._model.get_text_features(**inputs)
        return l2_normalize_np(feats.float().cpu().numpy())

    def wordmark_vector(self, image: Image.Image) -> np.ndarray:
        """Compatibility shim with legacy Catalog interface."""
        return self.embed([image], batch_size=1)[0]
