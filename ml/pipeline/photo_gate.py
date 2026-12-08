"""Real-Photo Logo Gate (Apache-2.0 Zero-Shot GroundingDINO / OWLv2) & IDAMA Design Edge Alignment.

1. OpenLogoGate:
   - Solves the blind spot of COCO detectors (which lack a 'logo' class) by using native HuggingFace
     `IDEA-Research/grounding-dino-tiny` or `google/owlv2-base-patch16-ensemble` (both Apache-2.0,
     `trust_remote_code=False`, 100% compatible with AMD ROCm, NVIDIA CUDA, and CPU).
   - Extracts candidate logo/emblem/signboard crops from cluttered real photos (signboards, packaging,
     e-commerce listings) before feeding them into Trademark LoRA v3.
2. IDAMA Intermediate Edge Domain (`to_design_edge_image`):
   - Inspired by NeurIPS IDAMA (Patent-Product Image Retrieval): converts both colorful real product
     photos and black-and-white patent design line drawings into a shared clean white-background
     edge/contour representation, enabling both:
       (a) Design patent photo <-> line drawing matching, and
       (b) Color-invariant counterfeit logo shape comparison.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch

from ..licenses import require_commercial_safe
from ..runtime import amp_context, select_device


DEFAULT_ZERO_SHOT_LOGO_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_LOGO_PROMPTS = "brand logo. company emblem. trademark symbol. storefront sign."


def to_design_edge_image(image: Image.Image, *, target_side: int = 384) -> Image.Image:
    """Convert an RGB logo or real product photo into a normalized B&W IDAMA intermediate edge/sketch image.

    Strips lighting/color bias so a photographed product or color-swapped counterfeit logo aligns cleanly
    with B&W design patent drawings or original trademark outlines.
    """
    work = image.convert("RGB").copy()
    if max(work.size) > target_side:
        work.thumbnail((target_side, target_side), Image.Resampling.LANCZOS)

    # Mild Gaussian smoothing suppresses photographic sensor/JPEG noise before Sobel gradient extraction.
    smooth = work.convert("L").filter(ImageFilter.GaussianBlur(radius=0.8))
    gray = np.asarray(smooth, dtype=np.float32)

    # Scharr-like gradient magnitude (more rotationally accurate than raw 3x3 Sobel).
    gx = (
        -3.0 * gray[:-2, :-2] + 3.0 * gray[:-2, 2:]
        - 10.0 * gray[1:-1, :-2] + 10.0 * gray[1:-1, 2:]
        - 3.0 * gray[2:, :-2] + 3.0 * gray[2:, 2:]
    ) / 16.0
    gy = (
        -3.0 * gray[:-2, :-2] - 10.0 * gray[:-2, 1:-1] - 3.0 * gray[:-2, 2:]
        + 3.0 * gray[2:, :-2] + 10.0 * gray[2:, 1:-1] + 3.0 * gray[2:, 2:]
    ) / 16.0
    mag = np.hypot(gx, gy)

    # Adaptive percentile normalization keeps both soft-contrast photos and crisp line drawings consistent.
    p95 = float(np.percentile(mag, 95))
    if p95 < 1e-3:
        return Image.new("RGB", work.size, (255, 255, 255))
    norm = np.clip(mag / max(p95, 12.0), 0.0, 1.0)
    # Soft thresholding suppresses faint background clutter while preserving crisp contours.
    edges = np.where(norm > 0.24, norm, 0.0)
    inverted = np.clip(255.0 * (1.0 - edges), 0.0, 255.0).astype(np.uint8)
    edge_img = Image.fromarray(inverted, mode="L").resize(work.size, Image.Resampling.BILINEAR)
    # Slight autocontrast to anchor ink black and paper white.
    edge_img = ImageOps.autocontrast(edge_img, cutoff=1)
    return edge_img.convert("RGB")


def enhance_low_res_query(image: Image.Image) -> Image.Image:
    """Zero-overhead unsharp + autocontrast view to restore blurred tiny-logo strokes without hallucination."""
    rgb = image.convert("RGB")
    sharpened = rgb.filter(ImageFilter.UnsharpMask(radius=1.6, percent=170, threshold=2))
    return ImageOps.autocontrast(sharpened, cutoff=1)


def crop_salient_foreground(image: Image.Image, *, pad_ratio: float = 0.08) -> tuple[Image.Image, list[int]]:
    """Fast zero-weight fallback foreground crop using edge energy when zero-shot detector finds no box."""
    rgb = image.convert("RGB")
    edge = to_design_edge_image(rgb, target_side=256).convert("L")
    ink = np.asarray(edge, dtype=np.uint8) < 210
    ys, xs = np.nonzero(ink)
    w, h = rgb.size
    if len(xs) < 16:
        return rgb, [0, 0, w, h]
    # Trim extreme 3% outliers so corner timestamps or photo borders do not expand the crop.
    x0 = int(np.percentile(xs, 3) * w / edge.width)
    x1 = int(np.percentile(xs, 97) * w / edge.width)
    y0 = int(np.percentile(ys, 3) * h / edge.height)
    y1 = int(np.percentile(ys, 97) * h / edge.height)
    px = int((x1 - x0) * pad_ratio)
    py = int((y1 - y0) * pad_ratio)
    box = [max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)]
    if box[2] - box[0] < 16 or box[3] - box[1] < 16:
        return rgb, [0, 0, w, h]
    return rgb.crop(tuple(box)), box


class OpenLogoGate:
    """Apache-2.0 native Transformers zero-shot logo/emblem localizer for real-world photos."""

    def __init__(
        self,
        model_id: str = DEFAULT_ZERO_SHOT_LOGO_MODEL,
        *,
        cache_dir: Path | None = None,
        device: str = "auto",
    ):
        require_commercial_safe(model_id)
        self.model_id = model_id
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.runtime = select_device(device)
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        kwargs = {"cache_dir": self.cache_dir} if self.cache_dir else {}
        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False, **kwargs)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, trust_remote_code=False, **kwargs
        ).to(self.runtime.device).eval()

    def detect_logos(
        self,
        image: Image.Image,
        *,
        prompts: str | Sequence[str] = DEFAULT_LOGO_PROMPTS,
        box_threshold: float = 0.28,
        text_threshold: float = 0.24,
        limit: int = 8,
    ) -> list[dict]:
        """Locate brand logos, emblems, and signboards inside a real-world photo."""
        self._load()
        rgb = image.convert("RGB")
        is_owl = "owlv2" in self.model_id.lower()

        if is_owl:
            text_list = [p.strip() for p in prompts.split(".") if p.strip()] if isinstance(prompts, str) else list(prompts)
            inputs = self._processor(text=[text_list], images=rgb, return_tensors="pt")
        else:
            text_str = prompts if isinstance(prompts, str) else ". ".join(prompts) + "."
            inputs = self._processor(images=rgb, text=text_str, return_tensors="pt")

        inputs = {k: v.to(self.runtime.device) for k, v in inputs.items()}
        with torch.inference_mode(), amp_context(self.runtime):
            outputs = self._model(**inputs)

        if is_owl:
            decoded = self._processor.post_process_grounded_object_detection(
                outputs=outputs,
                target_sizes=[(rgb.height, rgb.width)],
                threshold=box_threshold,
                text_labels=[text_list],
            )[0]
        else:
            decoded = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(rgb.height, rgb.width)],
            )[0]

        boxes = decoded["boxes"].float().cpu().tolist()
        scores = decoded["scores"].float().cpu().tolist()
        labels = decoded.get("text_labels", decoded.get("labels", []))

        results = []
        for idx in sorted(range(len(scores)), key=lambda i: -scores[i]):
            x0, y0, x1, y1 = boxes[idx]
            clipped = [
                max(0, math.floor(x0)),
                max(0, math.floor(y0)),
                min(rgb.width, math.ceil(x1)),
                min(rgb.height, math.ceil(y1)),
            ]
            if clipped[2] - clipped[0] < 12 or clipped[3] - clipped[1] < 12:
                continue
            results.append({
                "id": len(results) + 1,
                "label": str(labels[idx]) if idx < len(labels) else "logo",
                "score": round(float(scores[idx]), 4),
                "box": clipped,
            })
            if len(results) >= limit:
                break
        return results

    def extract_logo_crops(self, image: Image.Image, *, box_threshold: float = 0.28, pad_ratio: float = 0.08) -> list[dict]:
        """Return cropped PIL images for each detected logo (falls back to salient foreground crop if none found)."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        hits = self.detect_logos(rgb, box_threshold=box_threshold)
        crops = []
        for hit in hits:
            x0, y0, x1, y1 = hit["box"]
            px = int((x1 - x0) * pad_ratio)
            py = int((y1 - y0) * pad_ratio)
            padded = [max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)]
            crops.append({**hit, "padded_box": padded, "crop": rgb.crop(tuple(padded)), "source": "zero_shot_detector"})
        if not crops:
            fg_crop, fg_box = crop_salient_foreground(rgb, pad_ratio=pad_ratio)
            crops.append({
                "id": 1,
                "label": "salient_foreground_fallback",
                "score": 0.5,
                "box": fg_box,
                "padded_box": fg_box,
                "crop": fg_crop,
                "source": "edge_foreground_fallback",
            })
        return crops
