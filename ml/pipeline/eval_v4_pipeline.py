"""End-to-end quantitative benchmark for the Hotwide v4 foundational architecture:
1. Input Auto-Router (clean_logo / design_drawing / real_photo)
2. Real-Photo Logo Gate (Apache-2.0 GroundingDINO-tiny) -> Trademark LoRA v3 recovery on cluttered scenes
3. IDAMA Design Edge Alignment (colored mark <-> B&W patent line drawing)
4. NCL 13-2026 Goods & Services Recommender + Article 33 Distinctiveness Checker
5. Active Learning LoRA Feedback Loop (Hard-Negative suppression + Validation Regression Guard)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from ..monitoring.goods_recommender import NiceGoodsRecommender, check_distinctiveness
from ..monitoring.scorer import MultilingualTextEncoder
from ..retrieval.encoders import PluggableVisualEncoder
from ..retrieval.feedback_loop import FeedbackRecord, incremental_lora_update
from .photo_gate import OpenLogoGate, to_design_edge_image
from .router import route_input_image


def make_cluttered_photo(logo: Image.Image, seed: int) -> tuple[Image.Image, list[int]]:
    """Synthesize a realistic textured/gradient photographic scene containing a smaller embedded brand logo."""
    rng = np.random.default_rng(seed)
    w, h = 640, 480
    # Smooth outdoor/packaging gradient + fine camera sensor texture
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = 75 + 95 * (xx / w) + 28 * np.sin(yy / 42.0 + seed)
    bg[:, :, 1] = 85 + 70 * (yy / h) + 25 * np.cos(xx / 55.0 + seed)
    bg[:, :, 2] = 95 + 80 * ((xx + yy) / (w + h))
    bg += rng.normal(0, 12.0, size=bg.shape)
    scene = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")

    # Add realistic background packaging/signboard frame
    draw = ImageDraw.Draw(scene)
    bx0, by0 = int(rng.integers(140, 240)), int(rng.integers(110, 180))
    bw, bh = 180, 140
    draw.rectangle([bx0 - 12, by0 - 12, bx0 + bw + 12, by0 + bh + 12], fill=(242, 242, 240), outline=(45, 45, 45), width=3)

    patch = logo.convert("RGB").copy()
    patch.thumbnail((bw, bh), Image.Resampling.LANCZOS)
    px = bx0 + (bw - patch.width) // 2
    py = by0 + (bh - patch.height) // 2
    scene.paste(patch, (px, py))
    return scene, [bx0 - 12, by0 - 12, bx0 + bw + 12, by0 + bh + 12]


def make_design_line_drawing(seed: int) -> Image.Image:
    """Synthesize a clean B&W patent design line drawing (e.g., bottle/device contour)."""
    img = Image.new("RGB", (320, 320), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    if seed % 2 == 0:
        draw.rounded_rectangle([95, 70, 225, 260], radius=22, outline=(15, 15, 15), width=3)
        draw.rectangle([135, 35, 185, 70], outline=(15, 15, 15), width=3)
        draw.ellipse([125, 125, 195, 195], outline=(15, 15, 15), width=2)
    else:
        draw.ellipse([70, 70, 250, 250], outline=(15, 15, 15), width=3)
        draw.line([70, 160, 250, 160], fill=(15, 15, 15), width=2)
        draw.line([160, 70, 160, 250], fill=(15, 15, 15), width=2)
    return img


def main() -> None:
    t0 = time.perf_counter()
    hf_cache = Path(".lab/hf-cache")
    lora_dir = Path(".lab/models/trademark-lora-v4")
    manifest = json.loads(Path("data/brand_catalog_manifest.json").read_text(encoding="utf-8"))
    image_root = Path(".lab/datasets/brands/images")

    test_logos = [
        image_root / r["rel_path"]
        for r in manifest["records"]
        if r["split"] == "test" and r["role"] == "gallery" and not r.get("is_absent_brand") and (image_root / r["rel_path"]).exists()
    ][:12]

    # 1. Input Auto-Router benchmark (12 clean logos + 6 design drawings + 8 cluttered real photos)
    router_correct = 0
    router_total = 0
    for p in test_logos:
        with Image.open(p) as im:
            dec = route_input_image(im)
        router_correct += int(dec.route == "clean_logo")
        router_total += 1
    for i in range(6):
        dec = route_input_image(make_design_line_drawing(i))
        router_correct += int(dec.route == "design_drawing")
        router_total += 1
    photo_samples = []
    for i, p in enumerate(test_logos[:8]):
        with Image.open(p) as im:
            scene, gt_box = make_cluttered_photo(im, seed=100 + i)
            photo_samples.append((p, im.convert("RGB"), scene, gt_box))
            dec = route_input_image(scene)
            router_correct += int(dec.route == "real_photo")
            router_total += 1
    print(f"[v4 - Input Auto-Router] Accuracy={router_correct}/{router_total} ({100*router_correct/router_total:.1f}%)")

    # 2. Real-Photo OpenLogoGate (GroundingDINO-tiny, Apache-2.0) + LoRA v3 recovery
    vis_enc = PluggableVisualEncoder("trademark-lora", checkpoint_dir=lora_dir, cache_dir=hf_cache)
    logo_gate = OpenLogoGate(cache_dir=hf_cache)
    raw_sims = []
    gated_sims = []
    edge_sims = []
    detected_cnt = 0
    for p, clean_logo, scene, _ in photo_samples:
        clean_vec = vis_enc.embed([clean_logo])[0]
        raw_scene_vec = vis_enc.embed([scene])[0]
        raw_sims.append(float(clean_vec @ raw_scene_vec))

        crops = logo_gate.extract_logo_crops(scene, box_threshold=0.25)
        if crops[0]["source"] == "zero_shot_detector":
            detected_cnt += 1
        crop_vecs = vis_enc.embed([c["crop"] for c in crops])
        best_crop_sim = float(np.max(crop_vecs @ clean_vec))
        gated_sims.append(best_crop_sim)

        # 3. IDAMA edge alignment: clean color logo vs edge-converted drawing
        e_clean = vis_enc.embed([to_design_edge_image(clean_logo)])[0]
        e_crop = vis_enc.embed([to_design_edge_image(crops[0]["crop"])])[0]
        edge_sims.append(float(e_clean @ e_crop))

    print(
        f"[v4 - Real-Photo Logo Gate (GroundingDINO-tiny)] Detected={detected_cnt}/{len(photo_samples)} | "
        f"Raw scene sim={np.mean(raw_sims):.3f} -> Gated logo sim={np.mean(gated_sims):.3f} "
        f"(+{np.mean(gated_sims) - np.mean(raw_sims):.3f}) | IDAMA edge sim={np.mean(edge_sims):.3f}"
    )

    # 4. NCL 13-2026 Goods & Services Recommender + Distinctiveness Checker
    text_enc = MultilingualTextEncoder("e5-small", cache_dir=hf_cache)
    goods_rec = NiceGoodsRecommender(text_encoder=text_enc)
    goods_cases = [
        ("반려동물 강아지 수제 간식 온라인 쇼핑몰", {31, 35}),
        ("선글라스 및 광학 안경 제조 판매", {10}),  # NCL 13-2026 shift: Cl.9 -> Cl.10!
        ("구급차 및 소방 긴급구조차량 제조", {12}),  # NCL 13-2026 shift: Cl.9 -> Cl.12!
        ("AI 기반 클라우드 SaaS 플랫폼 개발", {42, 9}),
        ("특허 상표 분쟁 대응 및 지식재산 모니터링 법률 서비스", {45}),
        ("스킨케어 세럼 및 천연 화장품 브랜드", {3}),
        ("스페셜티 커피 원두 로스팅 및 베이커리 카페", {30, 43}),
        ("혀클리너 및 텀블러 주방용품 제조", {21}),  # NCL 13-2026 shift: tongue scraper -> Cl.21!
    ]
    goods_top1 = 0
    goods_top3 = 0
    for desc, expected_classes in goods_cases:
        recs = goods_rec.recommend(desc, top_k=3)
        top_classes = [r["nice_class"] for r in recs]
        goods_top1 += int(top_classes[0] in expected_classes)
        goods_top3 += int(bool(set(top_classes) & expected_classes))
    print(f"[v4 - NCL 13-2026 Goods Recommender] Top-1={goods_top1}/{len(goods_cases)} ({100*goods_top1/len(goods_cases):.1f}%), Top-3={goods_top3}/{len(goods_cases)}")

    dist_cases = [
        ("맛있는 김치", "HIGH_REFUSAL_RISK"),
        ("서울 프리미엄 커피 카페", "HIGH_REFUSAL_RISK"),
        ("BEST QUALITY KOREA SHOP", "HIGH_REFUSAL_RISK"),
        ("핫와이드 특허법률사무소", "DISTINCTIVE"),
        ("아이피휴면", "DISTINCTIVE"),
        ("NAVER CLOUD", "DISTINCTIVE"),
    ]
    dist_ok = sum(int(check_distinctiveness(name).status == exp) for name, exp in dist_cases)
    print(f"[v4 - Article 33 Distinctiveness Pre-Check] Passed {dist_ok}/{len(dist_cases)}")

    # 5. Active Learning LoRA Feedback Loop (in-memory dry run; verifies pair margin lift + zero val regression)
    fb_records = [
        FeedbackRecord(str(test_logos[0]), str(test_logos[1]), "false_positive", notes="visually similar but legally distinct"),
        FeedbackRecord(str(test_logos[2]), str(test_logos[3]), "similar_conflict", notes="lookalike imitation confirmed by attorney"),
    ]
    al_res = incremental_lora_update(
        lora_dir,
        fb_records,
        output_dir=None,  # dry-run verification without mutating production checkpoint
        hf_cache=hf_cache,
        steps=8,
        lr=3e-5,
    )
    print(
        f"[v4 - Active Learning LoRA Loop] Promoted={al_res['promoted']} | "
        f"FalsePos {al_res['before_pair_scores'][0]:.3f}->{al_res['after_pair_scores'][0]:.3f} | "
        f"ConflictPos {al_res['before_pair_scores'][1]:.3f}->{al_res['after_pair_scores'][1]:.3f} | "
        f"Val R@1 {al_res['pre_val_r1']}->{al_res['post_val_r1']}"
    )

    report = {
        "input_auto_router": {
            "correct": router_correct,
            "total": router_total,
            "accuracy_pct": round(100.0 * router_correct / router_total, 1),
        },
        "real_photo_logo_gate": {
            "model": "IDEA-Research/grounding-dino-tiny (Apache-2.0)",
            "detected_count": detected_cnt,
            "total_scenes": len(photo_samples),
            "raw_scene_sim_mean": round(float(np.mean(raw_sims)), 4),
            "gated_logo_sim_mean": round(float(np.mean(gated_sims)), 4),
            "similarity_gain": round(float(np.mean(gated_sims) - np.mean(raw_sims)), 4),
            "idama_edge_sim_mean": round(float(np.mean(edge_sims)), 4),
        },
        "ncl_13_2026_goods_recommender": {
            "edition": "NCL 13-2026",
            "top1_hits": goods_top1,
            "top3_hits": goods_top3,
            "total": len(goods_cases),
            "top1_pct": round(100.0 * goods_top1 / len(goods_cases), 1),
        },
        "distinctiveness_precheck": {
            "passed": dist_ok,
            "total": len(dist_cases),
        },
        "active_learning_lora_loop": al_res,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("docs/pipeline-v4-benchmark.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
