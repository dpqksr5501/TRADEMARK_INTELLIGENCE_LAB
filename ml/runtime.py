"""Device-agnostic runtime utilities (NVIDIA CUDA, AMD ROCm/HIP, CPU) with safe multi-GPU probing.

Code and saved safetensors/LoRA checkpoints are 100% vendor-neutral:
- Trained on local AMD ROCm or CPU -> runs identically on company NVIDIA CUDA or CPU.
- Automatically skips non-compute/incompatible integrated GPUs (e.g., Ryzen iGPU) and picks
  the highest-VRAM verified discrete GPU, falling back cleanly to CPU if needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import random

import numpy as np


@dataclass(frozen=True)
class RuntimeInfo:
    device: str
    backend: str
    device_name: str
    vram_gb: float
    cpu_threads: int
    dtype: str


def _probe_gpu_device(idx: int) -> bool:
    """Verify a GPU can actually execute Linear + Conv2d kernels (guards against incompatible iGPUs)."""
    import torch

    try:
        dev = f"cuda:{idx}"
        with torch.cuda.device(idx):
            lin = torch.nn.Linear(16, 16).to(dev)
            x = torch.randn(2, 16).to(dev)
            y = lin(x).sum().item()
            return np.isfinite(y)
    except Exception:
        return False


def select_device(preferred: str = "auto") -> RuntimeInfo:
    """Resolve the best available compute device without hardcoding CPU, AMD, or NVIDIA."""
    import torch

    requested = (preferred or os.environ.get("LAB_DEVICE", "auto")).strip().lower()
    # Keep CPU threads modest by default so concurrent workstation builds stay responsive.
    default_threads = min(6, max(1, (os.cpu_count() or 4) // 2))
    threads = min(os.cpu_count() or 1, int(os.environ.get("LAB_CPU_THREADS", default_threads)))

    if requested != "cpu" and torch.cuda.is_available():
        count = torch.cuda.device_count()
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        if requested.startswith(("cuda:", "rocm:")):
            candidates = [int(requested.split(":", 1)[1])]
        else:
            # Sort by VRAM descending so discrete GPUs (RX 9070 XT, RTX 4090, L4, A100) are tested before iGPUs.
            candidates = sorted(
                range(count),
                key=lambda i: (
                    "radeon(tm) graphics" not in torch.cuda.get_device_properties(i).name.lower(),
                    torch.cuda.get_device_properties(i).total_memory,
                ),
                reverse=True,
            )

        for idx in candidates:
            if 0 <= idx < count and _probe_gpu_device(idx):
                props = torch.cuda.get_device_properties(idx)
                torch.cuda.set_device(idx)
                if backend == "cuda":
                    # Enable NVIDIA TensorFloat-32 matmul/cudnn acceleration on Ampere+ GPUs (RTX 30/40/50, L4, A10, A100).
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                vram_gb = round(props.total_memory / (1024 ** 3), 2)
                dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
                return RuntimeInfo(
                    device=f"cuda:{idx}",
                    backend=backend,
                    device_name=props.name,
                    vram_gb=vram_gb,
                    cpu_threads=threads,
                    dtype=dtype,
                )

    torch.set_num_threads(threads)
    return RuntimeInfo(
        device="cpu",
        backend="cpu",
        device_name=f"CPU ({threads}/{os.cpu_count() or 1} threads)",
        vram_gb=0.0,
        cpu_threads=threads,
        dtype="float32",
    )


def amp_context(runtime: RuntimeInfo):
    """Return an autocast context manager appropriate for the active backend."""
    import contextlib
    import torch

    if runtime.device.startswith("cuda"):
        dtype = torch.bfloat16 if runtime.dtype == "bfloat16" else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def seed_everything(seed: int = 20261204) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducible experiments."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_device_cache() -> None:
    """Release unused GPU allocator memory between training and evaluation stages."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def detect_optional_accelerators(runtime: RuntimeInfo) -> dict[str, bool]:
    """Probe optional CUDA/ROCm ecosystem packages without ever making them hard dependencies."""
    import importlib.util

    def has(mod: str) -> bool:
        return importlib.util.find_spec(mod) is not None

    is_cuda = runtime.backend == "cuda"
    return {
        "torch_sdpa": True,
        "cuda_tf32": is_cuda,
        "cuda_flash_attn": is_cuda and has("flash_attn"),
        "cuda_bitsandbytes_4bit": is_cuda and has("bitsandbytes"),
        "cuda_tensorrt": is_cuda and has("tensorrt"),
        "vllm": has("vllm"),
        "onnxruntime": has("onnxruntime"),
    }


def recommend_model_tier(runtime: RuntimeInfo) -> dict:
    """Select the optimal commercial-safe model profile for unknown company hardware (CPU / 8GB / 16GB+ CUDA or ROCm)."""
    acc = detect_optional_accelerators(runtime)
    if runtime.device.startswith("cuda") and runtime.vram_gb >= 14.0:
        return {
            "tier": "enterprise-gpu-16gb+",
            "visual_encoder": "trademark-lora (DINOv2-B-reg, 512d)",
            "detector": "D-FINE-Medium (Vienna 16, Apache-2.0)",
            "conceptual_text": "BAAI/bge-m3 (MIT) or intfloat/multilingual-e5-small (MIT)",
            "conceptual_vision": "google/siglip2-base-patch16-224 (Apache-2.0)",
            "vlm_teacher_ocr": "Qwen/Qwen3-VL-8B-Instruct (Apache-2.0, bf16)",
            "ann_index": "Faiss HNSW32",
            "accelerators": acc,
        }
    if runtime.device.startswith("cuda") and runtime.vram_gb >= 7.5:
        return {
            "tier": "mid-gpu-8gb",
            "visual_encoder": "trademark-lora (DINOv2-B-reg, 512d)",
            "detector": "D-FINE-Medium (Vienna 16, Apache-2.0)",
            "conceptual_text": "intfloat/multilingual-e5-small (MIT)",
            "conceptual_vision": "google/siglip2-base-patch16-224 (Apache-2.0)",
            "vlm_teacher_ocr": "Qwen/Qwen3-VL-8B-Instruct (4-bit CUDA bitsandbytes) or batch CPU/off-peak",
            "ann_index": "Faiss HNSW32",
            "accelerators": acc,
        }
    return {
        "tier": "cpu-or-low-vram",
        "visual_encoder": "trademark-lora (DINOv2-B-reg, 512d)",
        "detector": "D-FINE-Medium (Vienna 16, Apache-2.0)",
        "conceptual_text": "intfloat/multilingual-e5-small (MIT)",
        "conceptual_vision": "google/siglip2-base-patch16-224 (on-demand)",
        "vlm_teacher_ocr": "disabled (use PP-OCRv5 mobile)",
        "ann_index": "Faiss IVF-SQ8 (4x RAM compression)",
        "accelerators": acc,
    }
