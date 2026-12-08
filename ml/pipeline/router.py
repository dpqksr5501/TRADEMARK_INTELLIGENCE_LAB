"""Fast zero-weight Input Image Auto-Router: distinguishes Clean Logos, Real Photos, and Patent Design Drawings.

Why this gate is foundational for Hotwide (patent law firm + IP-Hwyman platform):
- Clean trademark filings (digital SVG/PNG/gazette) go directly to Trademark LoRA + Vienna DETR + OCR.
- Mobile-captured real photos (signboards, packaging, e-commerce counterfeits) must first pass through
  the Real-Photo Logo Gate (open-vocabulary logo localization + foreground crop) so background noise
  does not corrupt visual similarity.
- Black-and-white design patent line drawings / sketches route to IDAMA intermediate edge-domain matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "clean_logo" | "real_photo" | "design_drawing"
    confidence: float
    metrics: dict[str, float]
    recommended_stages: tuple[str, ...]
    warnings_ko: list[str] = field(default_factory=list)


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    return np.hypot(gx, gy)


def route_input_image(image: Image.Image) -> RouteDecision:
    """Classify an uploaded image in <5ms on CPU with zero extra model weights."""
    orig_w, orig_h = image.size
    warnings: list[str] = []
    if min(orig_w, orig_h) < 96:
        warnings.append(f"입력 해상도가 낮습니다 ({orig_w}×{orig_h}px). 미세 도형·문자 인식 정확도가 떨어질 수 있습니다.")

    sample = image.convert("RGB").copy()
    sample.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(sample, dtype=np.float32)

    # 1. Border uniformity: digital logos & patent drawings almost always sit on a flat uniform margin.
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    border_diff = np.abs(border - bg_med).max(axis=1)
    border_uniform_ratio = float(np.mean(border_diff < 16.0))
    border_std = float(np.std(border))

    # 2. Quantized color diversity, exact background plateau & 1px photographic micro-noise.
    # Digital logos have exact flat background plateaus (<=2.5 RGB dev) and near-zero 1..8 RGB camera noise.
    # Real-world photographs (even clean studio shots) exhibit continuous lighting gradients / sensor noise.
    quant = (arr // 16).astype(np.int32)
    packed = quant[:, :, 0] * 256 + quant[:, :, 1] * 16 + quant[:, :, 2]
    unique_bins = int(np.unique(packed).size)
    horiz_diff = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).max(axis=2)
    flat_pixel_ratio = float(np.mean(horiz_diff < 3.0))
    micro_noise_ratio = float(np.mean((horiz_diff >= 1.0) & (horiz_diff <= 8.0)))
    exact_bg_ratio = float(np.mean(np.abs(arr - bg_med).max(axis=2) <= 2.5))

    # 3. Color saturation & white-paper ink profile (distinguishes B&W design line drawings from colored logos).
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    mean_sat = float(np.mean(sat))
    high_sat_ratio = float(np.mean(sat > 0.25))

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    white_bg_ratio = float(np.mean(gray > 235.0))
    dark_ink_ratio = float(np.mean(gray < 140.0))
    midtone_ratio = float(np.mean((gray >= 140.0) & (gray <= 235.0)))

    mag = _sobel_magnitude(gray)
    edge_ratio = float(np.mean(mag > 80.0))
    # Thin line-art has a high edge-to-ink ratio (strokes rather than filled solid shapes).
    stroke_thinness = float(edge_ratio / max(dark_ink_ratio, 0.01))

    metrics = {
        "border_uniform_ratio": round(border_uniform_ratio, 4),
        "border_std": round(border_std, 2),
        "exact_bg_ratio": round(exact_bg_ratio, 4),
        "micro_noise_ratio": round(micro_noise_ratio, 4),
        "unique_color_bins": unique_bins,
        "flat_pixel_ratio": round(flat_pixel_ratio, 4),
        "mean_saturation": round(mean_sat, 4),
        "white_bg_ratio": round(white_bg_ratio, 4),
        "dark_ink_ratio": round(dark_ink_ratio, 4),
        "midtone_ratio": round(midtone_ratio, 4),
        "stroke_thinness": round(stroke_thinness, 3),
    }

    # Decision rules (empirically calibrated on 150+ real logos, B&W patent drawings, and real photos):
    photo_signals = 0.0
    if micro_noise_ratio >= 0.22:
        photo_signals += 0.50
    elif micro_noise_ratio >= 0.16:
        photo_signals += 0.25
    if exact_bg_ratio < 0.30:
        photo_signals += 0.35
    elif exact_bg_ratio < 0.52:
        photo_signals += 0.15
    if border_uniform_ratio < 0.72:
        photo_signals += 0.25
    if flat_pixel_ratio < 0.52:
        photo_signals += 0.20

    if photo_signals >= 0.50:
        warnings.append("실사 사진(배경·조명 포함)으로 감지되어 로고 영역 자동 검출 및 전경 분리 경로를 적용합니다.")
        return RouteDecision(
            route="real_photo",
            confidence=round(min(0.99, 0.55 + 0.45 * min(1.0, photo_signals)), 3),
            metrics=metrics,
            recommended_stages=("open_logo_gate", "idama_edge_view", "trademark_lora_v3", "dense_patch_maxsim", "ocr_wordmark"),
            warnings_ko=warnings,
        )

    # Patent / Design line drawing: clean white background, almost zero saturation, sparse thin stroke lines.
    if (
        white_bg_ratio >= 0.72
        and mean_sat < 0.03
        and high_sat_ratio < 0.005
        and 0.010 <= dark_ink_ratio <= 0.16
        and stroke_thinness >= 0.65
    ):
        return RouteDecision(
            route="design_drawing",
            confidence=round(min(0.95, 0.65 + 0.25 * min(1.0, stroke_thinness / 1.5)), 3),
            metrics=metrics,
            recommended_stages=("idama_edge_view", "trademark_lora_v3", "vienna_detr", "dense_patch_maxsim"),
            warnings_ko=warnings,
        )

    return RouteDecision(
        route="clean_logo",
        confidence=round(min(0.99, 0.60 + 0.38 * border_uniform_ratio), 3),
        metrics=metrics,
        recommended_stages=("trademark_lora_v3", "idama_edge_view", "vienna_detr", "dense_patch_maxsim", "ocr_wordmark"),
        warnings_ko=warnings,
    )
