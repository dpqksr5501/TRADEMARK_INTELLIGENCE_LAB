"""Profile the five v4 model workloads in fresh processes (one cache size per run)."""

import argparse
from functools import lru_cache
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import psutil
import torch

from ml.detection.detector import ViennaObjectDetector
from ml.monitoring.scorer import MultilingualTextEncoder
from ml.pipeline.photo_gate import OpenLogoGate
from ml.retrieval.encoders import PluggableVisualEncoder
from ml.runtime import select_device


def profile(args):
    runtime = select_device(args.device)
    gpu = runtime.device.startswith("cuda")
    process = psutil.Process()
    if gpu:
        torch.cuda.reset_peak_memory_stats(runtime.device)

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    def construct(name):
        if name == "lora":
            return PluggableVisualEncoder("trademark-lora", checkpoint_dir=args.lora_dir,
                                          cache_dir=args.hf_cache, device=runtime.device)
        if name == "siglip2":
            return PluggableVisualEncoder("siglip2-base", cache_dir=args.hf_cache, device=runtime.device)
        if name == "e5":
            return MultilingualTextEncoder(cache_dir=args.hf_cache, device=runtime.device, local_files_only=True)
        if name == "vienna":
            return ViennaObjectDetector(args.detector_dir, device=runtime.device)
        return OpenLogoGate(cache_dir=args.hf_cache, device=runtime.device)

    stages = {
        "lora": lambda model: model.embed([image]),
        "grounding_dino": lambda model: model.detect_logos(image),
        "e5": lambda model: model.encode(["상표 등록 지정상품 추천"]),
        "vienna": lambda model: model.detect(image),
        "siglip2": lambda model: model.embed([image]),
    }

    @lru_cache(maxsize=args.cache_size)
    def load(name):
        return construct(name)

    stages_ms = {name: [] for name in stages}
    checksums = {}
    after_round = []
    for _ in range(args.rounds):
        for name, infer in stages.items():
            start = perf_counter()
            result = infer(load(name))
            if gpu:
                torch.cuda.synchronize(runtime.device)
            stages_ms[name].append(round(1000 * (perf_counter() - start), 2))
            canonical = result.round(5).tolist() if isinstance(result, np.ndarray) else result
            digest = sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
            if checksums.setdefault(name, digest) != digest:
                raise RuntimeError(f"Results changed after another stage ran: {name}")
        after_round.append(round(process.memory_info().rss / 2**20, 2))

    memory = process.memory_info()
    if hasattr(memory, "peak_wset"):
        peak_rss_bytes = memory.peak_wset
    else:
        import sys
        from resource import RUSAGE_SELF, getrusage

        peak_rss_bytes = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    stats = {
        "device": runtime.device_name,
        "backend": runtime.backend,
        "dtype": runtime.dtype,
        "cache_size": args.cache_size,
        "peak_process_rss_mib": round(peak_rss_bytes / 2**20, 2),
        "after_round_rss_mib": after_round,
        "peak_torch_allocated_mib": round(torch.cuda.max_memory_allocated(runtime.device) / 2**20, 2) if gpu else None,
        "peak_torch_reserved_mib": round(torch.cuda.max_memory_reserved(runtime.device) / 2**20, 2) if gpu else None,
        "stage_ms": stages_ms,
        "round_ms": [round(sum(values), 2) for values in zip(*stages_ms.values())],
        "checksums": checksums,
    }
    load.cache_clear()
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    stats["after_release_rss_mib"] = round(process.memory_info().rss / 2**20, 2)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-size", type=int, choices=(1, 5), required=True)
    parser.add_argument("--rounds", type=int, choices=range(2, 11), default=3)
    parser.add_argument("--image", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/benchmark_backgrounds/bikepolo.jpg")
    parser.add_argument("--hf-cache", type=Path, default=Path(".lab/hf-cache"))
    parser.add_argument("--lora-dir", type=Path, default=Path(".lab/models/trademark-lora-v4"))
    parser.add_argument("--detector-dir", type=Path, default=Path(".lab/models/vienna-detr-v2-r50"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(profile(args), indent=2)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
