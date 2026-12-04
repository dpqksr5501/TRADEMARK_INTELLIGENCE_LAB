"""Evaluate cross-modal conceptual & multilingual trademark similarity using SigLIP 2 (Apache-2.0).

Tests whether text queries (English, Korean, Vietnamese, Indonesian, Malay) retrieve the
corresponding visual brand symbol/emblem even when zero text appears inside the image —
addressing the legal 'conceptual similarity (관념 유사)' requirement alongside visual similarity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .encoders import PluggableVisualEncoder


# Multilingual conceptual queries paired with real brand IDs present in Simple Icons (icon-only images, NO text!).
CONCEPTUAL_QUERIES: list[dict] = [
    {"query": "apple fruit", "lang": "en", "target_brand": "si:apple"},
    {"query": "사과 모양 로고", "lang": "ko", "target_brand": "si:apple"},
    {"query": "quả táo", "lang": "vi", "target_brand": "si:apple"},
    {"query": "whale carrying containers ship", "lang": "en", "target_brand": "si:docker"},
    {"query": "고래와 컨테이너 로고", "lang": "ko", "target_brand": "si:docker"},
    {"query": "steering wheel helm nautical", "lang": "en", "target_brand": "si:kubernetes"},
    {"query": "선박 조타륜 키", "lang": "ko", "target_brand": "si:kubernetes"},
    {"query": "cat silhouette octocat", "lang": "en", "target_brand": "si:github"},
    {"query": "orange cloud", "lang": "en", "target_brand": "si:cloudflare"},
    {"query": "주황색 구름 아이콘", "lang": "ko", "target_brand": "si:cloudflare"},
    {"query": "jumping wild cat puma", "lang": "en", "target_brand": "si:puma"},
    {"query": "뛰어오르는 퓨마 동물", "lang": "ko", "target_brand": "si:puma"},
    {"query": "three stripes mountain", "lang": "en", "target_brand": "si:adidas"},
    {"query": "play button triangle video", "lang": "en", "target_brand": "si:youtube"},
    {"query": "sound waves music circle", "lang": "en", "target_brand": "si:spotify"},
    {"query": "camera lens square", "lang": "en", "target_brand": "si:instagram"},
]


def run_conceptual_eval(manifest_path: Path, image_root: Path, hf_cache: Path, output_path: Path, device: str = "auto") -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Use ONLY pure symbol images (icon_color) so the model cannot cheat via embedded text!
    icon_rows = [
        r for r in manifest["records"]
        if r["variant"] == "icon_color" and (image_root / r["rel_path"]).exists()
    ]
    available_brands = {r["brand_id"]: i for i, r in enumerate(icon_rows)}
    active_queries = [q for q in CONCEPTUAL_QUERIES if q["target_brand"] in available_brands]
    if not active_queries:
        raise RuntimeError("No conceptual query target brands found in icon_color gallery.")

    encoder = PluggableVisualEncoder("siglip2-base", cache_dir=hf_cache, device=device)
    imgs = []
    for r in icon_rows:
        with Image.open(image_root / r["rel_path"]) as im:
            imgs.append(im.convert("RGB"))

    img_vecs = encoder.embed(imgs, batch_size=32)
    txt_vecs = encoder.encode_text([q["query"] for q in active_queries])
    sim = txt_vecs @ img_vecs.T

    details = []
    top1 = top5 = top10 = 0
    for i, q in enumerate(active_queries):
        gold = available_brands[q["target_brand"]]
        order = np.argsort(-sim[i])
        rank = int(np.where(order == gold)[0][0]) + 1
        top1 += int(rank == 1)
        top5 += int(rank <= 5)
        top10 += int(rank <= 10)
        details.append({
            "query": q["query"],
            "lang": q["lang"],
            "target_brand": q["target_brand"],
            "rank": rank,
            "gold_score": round(float(sim[i, gold]), 4),
            "top1_pred": icon_rows[int(order[0])]["brand_id"],
            "top1_score": round(float(sim[i, order[0]]), 4),
        })

    n = len(active_queries)
    report = {
        "model": encoder.version,
        "gallery_pure_icons": len(icon_rows),
        "n_queries": n,
        "recall@1": round(top1 / n, 4),
        "recall@5": round(top5 / n, 4),
        "recall@10": round(top10 / n, 4),
        "details": details,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[conceptual] SigLIP 2 pure-icon gallery={len(icon_rows)} | R@1={top1}/{n} R@5={top5}/{n} R@10={top10}/{n}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multilingual conceptual trademark search with SigLIP 2.")
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--image-root", type=Path, default=Path(".lab/datasets/brands/images"))
    parser.add_argument("--hf-cache", type=Path, default=Path(".lab/hf-cache"))
    parser.add_argument("--output", type=Path, default=Path("docs/conceptual-siglip2-benchmark.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_conceptual_eval(args.manifest, args.image_root, args.hf_cache, args.output, args.device)


if __name__ == "__main__":
    main()
