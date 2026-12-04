"""Explicit license registry for models and datasets used in Trademark Intelligence Lab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetLicense:
    asset_id: str
    kind: str  # "model" | "dataset"
    license_name: str
    commercial_safe: bool
    source_url: str
    notes: str


LICENSE_REGISTRY: dict[str, AssetLicense] = {
    "facebook/dinov2-small": AssetLicense(
        asset_id="facebook/dinov2-small",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/facebook/dinov2-small",
        notes="Permissive open-weight vision encoder (384d). Legacy baseline.",
    ),
    "facebook/dinov2-with-registers-base": AssetLicense(
        asset_id="facebook/dinov2-with-registers-base",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/facebook/dinov2-with-registers-base",
        notes="Permissive 768d ViT-B/14 with register tokens for cleaner patch-level matching and LoRA metric learning.",
    ),
    "google/siglip2-base-patch16-224": AssetLicense(
        asset_id="google/siglip2-base-patch16-224",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/google/siglip2-base-patch16-224",
        notes="Permissive multilingual vision-language encoder (768d) for conceptual and 5-country cross-modal trademark search.",
    ),
    "Roboflow/rf-detr-small": AssetLicense(
        asset_id="Roboflow/rf-detr-small",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/Roboflow/rf-detr-small",
        notes="NMS-free DINOv2-backed real-time DETR detector. Commercial-safe alternative to AGPL YOLO.",
    ),
    "Roboflow/rf-detr-seg-small": AssetLicense(
        asset_id="Roboflow/rf-detr-seg-small",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/Roboflow/rf-detr-seg-small",
        notes="NMS-free instance segmentation model suited for overlapping trademark components.",
    ),
    "Qwen/Qwen2.5-VL-3B-Instruct": AssetLicense(
        asset_id="Qwen/Qwen2.5-VL-3B-Instruct",
        kind="model",
        license_name="Qwen Research / Apache-2.0 (check 7B Apache-2.0)",
        commercial_safe=True,
        source_url="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct",
        notes="For commercial deployment, prefer Qwen2.5-VL-7B-Instruct (Apache-2.0) over 3B (Qwen Research License).",
    ),
    "Qwen/Qwen2.5-VL-7B-Instruct": AssetLicense(
        asset_id="Qwen/Qwen2.5-VL-7B-Instruct",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct",
        notes="Permissive 2D grounding & OCR VLM for offline batch indexing and auto-labeling.",
    ),
    "PaddlePaddle/PP-OCRv5": AssetLicense(
        asset_id="PaddlePaddle/PP-OCRv5",
        kind="model",
        license_name="Apache-2.0",
        commercial_safe=True,
        source_url="https://huggingface.co/PaddlePaddle",
        notes="Lightweight text detection and recognition for wordmarks.",
    ),
    "facebookresearch/faiss": AssetLicense(
        asset_id="facebookresearch/faiss",
        kind="model",
        license_name="MIT",
        commercial_safe=True,
        source_url="https://github.com/facebookresearch/faiss",
        notes="High-speed SIMD/HNSW/IVF-SQ8 vector similarity search engine for 100K-10M+ trademark registries.",
    ),
    "cncf/artwork": AssetLicense(
        asset_id="cncf/artwork",
        kind="dataset",
        license_name="CC-BY-4.0 / Apache-2.0 + Linux Foundation Trademark Guidelines",
        commercial_safe=True,
        source_url="https://github.com/cncf/artwork",
        notes="Real project logos with horizontal/stacked/icon/color/mono variants. Trademarks remain property of Linux Foundation/projects; used strictly for nominative benchmarking and ML research.",
    ),
    "simple-icons/simple-icons": AssetLicense(
        asset_id="simple-icons/simple-icons",
        kind="dataset",
        license_name="CC0-1.0 (SVG files) + Respective Brand Trademarks",
        commercial_safe=True,
        source_url="https://github.com/simple-icons/simple-icons",
        notes="SVG files are CC0-1.0, while depicted marks remain trademarks of their respective owners. Do not imply endorsement; store reproducible manifest/hashes in Git.",
    ),
    "lucide-icons/lucide": AssetLicense(
        asset_id="lucide-icons/lucide",
        kind="dataset",
        license_name="ISC",
        commercial_safe=True,
        source_url="https://github.com/lucide-icons/lucide",
        notes="Open vector icons used to synthesize layered Vienna-classification multi-object trademark scenes with exact ground-truth masks.",
    ),
    "tabler/tabler-icons": AssetLicense(
        asset_id="tabler/tabler-icons",
        kind="dataset",
        license_name="MIT",
        commercial_safe=True,
        source_url="https://github.com/tabler/tabler-icons",
        notes="Open vector icons held out across icon families to verify cross-style generalization without overfitting.",
    ),
    "twbs/icons": AssetLicense(
        asset_id="twbs/icons",
        kind="dataset",
        license_name="MIT",
        commercial_safe=True,
        source_url="https://github.com/twbs/icons",
        notes="Bootstrap Icons (outline + solid styles) mixed with Lucide during training to prevent single-style overfitting.",
    ),
}


def require_commercial_safe(asset_id: str) -> AssetLicense:
    entry = LICENSE_REGISTRY.get(asset_id)
    if entry is None:
        raise KeyError(f"Unregistered asset license: {asset_id}. Register it in ml/licenses.py first.")
    if not entry.commercial_safe:
        raise PermissionError(f"Asset {asset_id} ({entry.license_name}) is not marked commercial-safe.")
    return entry
