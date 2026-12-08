"""Comprehensive External-Grade Stress & End-to-End Evaluation Suite (500+ test cases).

Designed for rigorous company/external review on local RX 9070 XT (ROCm) or NVIDIA CUDA:
- Suite A (378 unseen brand queries vs full 340-brand gallery):
    7 adversarial deformations (subtle hue shift, 48px tiny scale, 1.45x aspect stretch,
    mirror flip, 25-deg rotation, 30% occlusion, B&W design line drawing).
- Suite B (50 logo composites on photo or prepared backgrounds):
    B-1: 30 single-logo composites (Raw vs OpenLogoGate -> LoRA retrieval).
    B-2: 20 overlapping two-brand composites (40 instances) measuring object
         separation AND end-to-end brand identification of BOTH overlapped logos.
- Suite C (150-image Input Auto-Router confusion matrix):
    54 clean logos + 40 B&W design drawings + 50 logo composites.
- Suite D (96-case Text/Monitoring suite):
    60 phonetic/dominant-part pairs (30 pos + 30 hard neg) + 20 NCL 13-2026 + 16 distinctiveness.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from ml.retrieval.names import latin_fold, match_name, normalize_name
from ..monitoring.goods_recommender import NiceGoodsRecommender, check_distinctiveness
from ..monitoring.scorer import MultilingualTextEncoder
from ..retrieval.encoders import PluggableVisualEncoder
from ..retrieval.evaluate import audit_leakage, load_images, verify_manifest_images
from ..retrieval.reranker import prepare_salient_patches, prepared_patch_maxsim
from ..runtime import clear_device_cache
from .photo_gate import OpenLogoGate, enhance_low_res_query, to_design_edge_image
from .photo_challenge import project_badge
from .router import route_input_image


# --- Deformation helpers for Suite A ---

def shift_hue(image: Image.Image, shift_deg: float) -> Image.Image:
    """Shift non-neutral colors in HSV space by shift_deg (simulates ambiguous re-coloring counterfeits)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    out = rgb.copy()
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin
    # Only shift pixels with noticeable color saturation (preserve white/black background).
    mask = delta > 0.12
    ys, xs = np.nonzero(mask)
    shift = (shift_deg % 360.0) / 360.0
    for y, x in zip(ys, xs):
        r, g, b = float(rgb[y, x, 0]), float(rgb[y, x, 1]), float(rgb[y, x, 2])
        hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
        nr, ng, nb = colorsys.hsv_to_rgb((hh + shift) % 1.0, min(1.0, ss * 1.05), vv)
        out[y, x] = (nr, ng, nb)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def tiny_scale(image: Image.Image, side: int = 48) -> Image.Image:
    orig = image.convert("RGB")
    small = orig.resize((side, side), Image.Resampling.BILINEAR)
    return small.resize((256, 256), Image.Resampling.BICUBIC)


def stretch_aspect(image: Image.Image, ratio: float = 1.45, horizontal: bool = True) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    if horizontal:
        return rgb.resize((max(32, int(w * ratio)), h), Image.Resampling.BICUBIC)
    return rgb.resize((w, max(32, int(h * ratio))), Image.Resampling.BICUBIC)


def rotate_logo(image: Image.Image, angle: float = 25.0) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bg = tuple(int(v) for v in np.median(border, axis=0))
    return rgb.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg)


def occlude_logo(image: Image.Image, frac: float = 0.30, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    oh = max(12, int(h * frac))
    ow = max(12, int(w * frac))
    y0 = int(rng.integers(h // 6, max(h // 6 + 1, h - oh - h // 6)))
    x0 = int(rng.integers(w // 6, max(w // 6 + 1, w - ow - w // 6)))
    color = int(rng.choice([30, 128, 240]))
    arr[y0 : y0 + oh, x0 : x0 + ow] = color
    return Image.fromarray(arr, mode="RGB")


def run_raster_occlusion(vis_enc, manifest, image_root, g_vecs, brand_to_gidx):
    """Cover a measured fraction of the query raster using independent filing variants."""
    gallery_pixels = {r["pixel_sha"] for r in manifest["records"] if r["role"] == "gallery"}
    queries = {}
    for row in manifest["records"]:
        if (row["split"] == "test" and row["role"] == "query" and row["brand_id"] in brand_to_gidx
                and row["pixel_sha"] not in gallery_pixels):
            queries.setdefault(row["brand_id"], row)
    gold = [brand_to_gidx[brand] for brand in queries]
    originals = load_images(list(queries.values()), image_root)
    report = {}
    for area in (0.30, 0.45):
        rng = np.random.default_rng(741)
        images, fractions = [], []
        for image in originals:
            width, height = image.size
            ow = max(1, round(width * np.sqrt(area)))
            oh = max(1, min(height, round(area * width * height / ow)))
            x = int(rng.integers(0, width - ow + 1))
            y = int(rng.integers(0, height - oh + 1))
            masked = image.copy()
            masked.paste((128, 128, 128), (x, y, x + ow, y + oh))
            images.append(masked)
            fractions.append(ow * oh / (width * height))
        report[f"area_{int(area * 100)}pct"] = {
            **summarize_ranks(vis_enc.embed(images) @ g_vecs.T, gold),
            "raster_area_covered_range": [round(min(fractions), 4), round(max(fractions), 4)],
        }
    return report


# --- Logo composite generators ---

def load_real_backgrounds() -> list[Image.Image]:
    directory = Path(__file__).resolve().parents[2] / "data" / "benchmark_backgrounds"
    paths = [directory / name for name in ("bikepolo.jpg", "inspection.webp", "shape-study.webp")]
    bgs = []
    for p in paths:
        with Image.open(p) as im:
            bgs.append(im.convert("RGB"))
    return bgs


def sample_photo_crop(bgs: list[Image.Image], rng: np.random.Generator, size: tuple[int, int] = (640, 480)) -> Image.Image:
    base = bgs[int(rng.integers(0, len(bgs)))]
    bw, bh = base.size
    cw = min(bw, int(rng.integers(max(320, bw // 2), max(321, bw + 1))))
    ch = min(bh, int(rng.integers(max(240, bh // 2), max(241, bh + 1))))
    x0 = int(rng.integers(0, max(1, bw - cw + 1)))
    y0 = int(rng.integers(0, max(1, bh - ch + 1)))
    crop = base.crop((x0, y0, x0 + cw, y0 + ch)).resize(size, Image.Resampling.LANCZOS)
    # Mild exposure/contrast variation simulating real camera lighting.
    crop = ImageEnhance.Brightness(crop).enhance(float(rng.uniform(0.85, 1.15)))
    return crop


def paste_logo_sticker(scene: Image.Image, logo: Image.Image, box_xy: tuple[int, int], target_size: tuple[int, int], *, angle: float = 0.0) -> list[int]:
    """Composite a real logo badge onto a real photograph with slight border & optional tilt."""
    patch = logo.convert("RGB").copy()
    patch.thumbnail(target_size, Image.Resampling.LANCZOS)
    pad = 8
    card = Image.new("RGBA", (patch.width + 2 * pad, patch.height + 2 * pad), (248, 248, 246, 250))
    card.paste(patch, (pad, pad))
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, card.width - 1, card.height - 1], outline=(55, 55, 55, 220), width=2)
    if abs(angle) > 0.5:
        card = card.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    x0 = max(4, min(scene.width - card.width - 4, box_xy[0]))
    y0 = max(4, min(scene.height - card.height - 4, box_xy[1]))
    scene.paste(card, (x0, y0), card)
    return [x0, y0, x0 + card.width, y0 + card.height]


def box_iou(a: list[int], b: list[int]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1, aa + ab - inter)


def summarize_ranks(sim: np.ndarray, gold_indices: list[int]) -> dict:
    r1 = r5 = r10 = 0
    mrr = 0.0
    pos_scores = []
    for i, gold in enumerate(gold_indices):
        scores = sim[i]
        order = np.argsort(-scores)
        rank = int(np.where(order == gold)[0][0]) + 1
        r1 += int(rank == 1)
        r5 += int(rank <= 5)
        r10 += int(rank <= 10)
        mrr += 1.0 / rank
        pos_scores.append(float(scores[gold]))
    n = max(1, len(gold_indices))
    return {
        "n": n,
        "recall@1_pct": round(100.0 * r1 / n, 1),
        "recall@5_pct": round(100.0 * r5 / n, 1),
        "recall@10_pct": round(100.0 * r10 / n, 1),
        "mrr": round(mrr / n, 4),
        "pos_sim_mean": round(float(np.mean(pos_scores)), 4),
    }


def run_suite_a(vis_enc: PluggableVisualEncoder, gallery_rows: list[dict], unseen_rows: list[dict], image_root: Path) -> dict:
    """Suite A: 7 hard deformations across ALL unseen test brands (7 x 54 = 378 queries vs 340 gallery)."""
    g_imgs = []
    for r in gallery_rows:
        with Image.open(image_root / r["rel_path"]) as im:
            g_imgs.append(im.convert("RGB"))
    g_vecs, g_patches = vis_enc.embed_with_patches(g_imgs, batch_size=32)
    prepared_gallery = [prepare_salient_patches(grid) for grid in g_patches]
    del g_patches
    g_edge_vecs = vis_enc.embed([to_design_edge_image(im) for im in g_imgs], batch_size=32)
    brand_to_gidx = {r["brand_id"]: i for i, r in enumerate(gallery_rows)}

    base_unseen_imgs = []
    gold_indices = []
    for r in unseen_rows:
        with Image.open(image_root / r["rel_path"]) as im:
            base_unseen_imgs.append(im.convert("RGB"))
        gold_indices.append(brand_to_gidx[r["brand_id"]])

    deformations = {
        "subtle_hue_shift_90deg": [shift_hue(im, 85.0 + (i % 5) * 15.0) for i, im in enumerate(base_unseen_imgs)],
        "ultra_tiny_32px": [tiny_scale(im, 32) for im in base_unseen_imgs],
        "tiny_scale_48px": [tiny_scale(im, 48) for im in base_unseen_imgs],
        "aspect_stretch_1.45x": [stretch_aspect(im, 1.45, horizontal=(i % 2 == 0)) for i, im in enumerate(base_unseen_imgs)],
        "mirror_flip": [ImageOps.mirror(im) for im in base_unseen_imgs],
        "rotation_25deg": [rotate_logo(im, 25.0 if i % 2 == 0 else -25.0) for i, im in enumerate(base_unseen_imgs)],
        "occlusion_30pct": [occlude_logo(im, 0.30, seed=i) for i, im in enumerate(base_unseen_imgs)],
        "heavy_occlusion_45pct": [occlude_logo(im, 0.45, seed=100 + i) for i, im in enumerate(base_unseen_imgs)],
        "bw_design_line_drawing": [to_design_edge_image(im) for im in base_unseen_imgs],
    }

    results = {}
    for name, imgs in deformations.items():
        if name in ("occlusion_30pct", "heavy_occlusion_45pct"):
            q_vecs, q_patches = vis_enc.embed_with_patches(imgs, batch_size=32)
        else:
            q_vecs = vis_enc.embed(imgs, batch_size=32)
            q_patches = None
        sim_single = q_vecs @ g_vecs.T
        res = {"single_view": summarize_ranks(sim_single, gold_indices)}

        if name in ("ultra_tiny_32px", "tiny_scale_48px"):
            q_sharp = vis_enc.embed([enhance_low_res_query(im) for im in imgs], batch_size=32)
            sim_tta = 0.55 * sim_single + 0.45 * (q_sharp @ g_vecs.T)
            res["sharpen_tta"] = summarize_ranks(sim_tta, gold_indices)
        elif name in ("occlusion_30pct", "heavy_occlusion_45pct") and q_patches is not None:
            sim_rr = sim_single.copy()
            for qi in range(len(imgs)):
                top_k = np.argsort(-sim_single[qi])[:15]
                query = prepare_salient_patches(q_patches[qi])
                for gi in top_k:
                    p_score, _, _ = prepared_patch_maxsim(query, prepared_gallery[int(gi)])
                    sim_rr[qi, int(gi)] = 0.70 * float(sim_single[qi, int(gi)]) + 0.30 * p_score
            res["topk_maxsim_rerank"] = summarize_ranks(sim_rr, gold_indices)
        elif name == "mirror_flip":
            # Dual-view: max(orig, mirrored) catches mirror-theft counterfeits!
            q_mir = vis_enc.embed([ImageOps.mirror(im) for im in imgs], batch_size=32)
            sim_dual = np.maximum(sim_single, 0.98 * (q_mir @ g_vecs.T))
            res["dual_view_mirror_defense"] = summarize_ranks(sim_dual, gold_indices)
        elif name == "bw_design_line_drawing":
            # IDAMA Edge-to-Edge alignment vs standard RGB gallery matching
            sim_idama = q_vecs @ g_edge_vecs.T
            res["idama_edge_aligned"] = summarize_ranks(sim_idama, gold_indices)

        results[name] = res
        headline = (
            res.get("sharpen_tta")
            or res.get("topk_maxsim_rerank")
            or res.get("dual_view_mirror_defense")
            or res.get("idama_edge_aligned")
            or res["single_view"]
        )
        print(
            f"  [Suite A - {name:24s}] n={headline['n']} | R@1={headline['recall@1_pct']:5.1f}% | "
            f"R@5={headline['recall@5_pct']:5.1f}% | MRR={headline['mrr']:.3f}",
            flush=True,
        )
    return {"gallery_size": len(gallery_rows), "unseen_brands_tested": len(unseen_rows), "total_queries": len(unseen_rows) * len(deformations), "deformations": results, "_g_vecs": g_vecs, "_brand_to_gidx": brand_to_gidx}


def run_suite_b(
    vis_enc: PluggableVisualEncoder,
    logo_gate: OpenLogoGate,
    unseen_rows: list[dict],
    image_root: Path,
    g_vecs: np.ndarray,
    brand_to_gidx: dict[str, int],
) -> tuple[dict, list[Image.Image]]:
    """Suite B: 30 single-logo composites and 20 overlapping two-brand composites."""
    bgs = load_real_backgrounds()
    rng = np.random.default_rng(20261208)
    router_real_photos: list[Image.Image] = []

    # --- B-1: 30 single-logo composites ---
    raw_r1 = raw_r5 = gated_r1 = gated_r5 = det_hits = 0
    b1_n = min(30, len(unseen_rows))
    for i in range(b1_n):
        row = unseen_rows[i]
        gold = brand_to_gidx[row["brand_id"]]
        with Image.open(image_root / row["rel_path"]) as im:
            logo = im.convert("RGB")
        scene = sample_photo_crop(bgs, rng)
        sz = int(rng.integers(120, 210))
        bx = int(rng.integers(40, 640 - sz - 60))
        by = int(rng.integers(40, 480 - sz - 60))
        gt_box = paste_logo_sticker(scene, logo, (bx, by), (sz, sz), angle=float(rng.uniform(-12, 12)))
        router_real_photos.append(scene)

        # Raw scene (NO logo gate)
        raw_vec = vis_enc.embed([scene])[0]
        raw_order = np.argsort(-(g_vecs @ raw_vec))
        raw_rank = int(np.where(raw_order == gold)[0][0]) + 1
        raw_r1 += int(raw_rank == 1)
        raw_r5 += int(raw_rank <= 5)

        # WITH OpenLogoGate (GroundingDINO-tiny) -> LoRA v3
        crops = logo_gate.extract_logo_crops(scene, box_threshold=0.22)
        if any(box_iou(c["box"], gt_box) >= 0.40 for c in crops if c["source"] == "zero_shot_detector"):
            det_hits += 1
        crop_vecs = vis_enc.embed([c["crop"] for c in crops])
        best_scores = (crop_vecs @ g_vecs.T).max(axis=0)
        gated_order = np.argsort(-best_scores)
        gated_rank = int(np.where(gated_order == gold)[0][0]) + 1
        gated_r1 += int(gated_rank == 1)
        gated_r5 += int(gated_rank <= 5)

    print(
        f"  [Suite B-1 Single-Logo Composite (n={b1_n})] Det IoU>=0.40={det_hits}/{b1_n} ({100*det_hits/b1_n:.1f}%) | "
        f"Raw R@1={100*raw_r1/b1_n:.1f}% (R@5={100*raw_r5/b1_n:.1f}%) -> "
        f"Gated R@1={100*gated_r1/b1_n:.1f}% (R@5={100*gated_r5/b1_n:.1f}%)",
        flush=True,
    )

    # --- B-2: 20 composites with two overlapping unseen logos ---
    b2_scenes = 20
    both_boxes_separated = 0
    total_instances = b2_scenes * 2
    inst_r1 = 0
    inst_r5 = 0
    both_brands_r1 = 0
    both_brands_r5 = 0
    distinct_box_scenes = 0
    scene_top2_hits = 0
    scene_top2_both = 0

    for i in range(b2_scenes):
        r_a = unseen_rows[(2 * i) % len(unseen_rows)]
        r_b = unseen_rows[(2 * i + 1) % len(unseen_rows)]
        gold_a, gold_b = brand_to_gidx[r_a["brand_id"]], brand_to_gidx[r_b["brand_id"]]
        with Image.open(image_root / r_a["rel_path"]) as ia, Image.open(image_root / r_b["rel_path"]) as ib:
            logo_a, logo_b = ia.convert("RGB"), ib.convert("RGB")

        scene = sample_photo_crop(bgs, rng)
        sz = int(rng.integers(145, 185))
        ax, ay = int(rng.integers(70, 210)), int(rng.integers(80, 190))
        box_a = paste_logo_sticker(scene, logo_a, (ax, ay), (sz, sz), angle=float(rng.uniform(-8, 8)))
        # Overlap second logo by ~20-30% horizontally/diagonally on top of first logo!
        aw = box_a[2] - box_a[0]
        ah = box_a[3] - box_a[1]
        bx = box_a[0] + int(aw * float(rng.uniform(0.62, 0.78)))
        by = box_a[1] + int(ah * float(rng.uniform(0.15, 0.40)))
        box_b = paste_logo_sticker(scene, logo_b, (bx, by), (sz, sz), angle=float(rng.uniform(-8, 8)))
        router_real_photos.append(scene)

        crops = logo_gate.extract_logo_crops(scene, box_threshold=0.20)
        zs_boxes = [c["box"] for c in crops if c["source"] == "zero_shot_detector"]
        hit_a = any(box_iou(b, box_a) >= 0.35 for b in zs_boxes)
        hit_b = any(box_iou(b, box_b) >= 0.35 for b in zs_boxes)
        if hit_a and hit_b:
            both_boxes_separated += 1
        matched_a = {i for i, box in enumerate(zs_boxes) if box_iou(box, box_a) >= 0.35}
        matched_b = {i for i, box in enumerate(zs_boxes) if box_iou(box, box_b) >= 0.35}
        distinct_box_scenes += int(bool(matched_a and matched_b and len(matched_a | matched_b) >= 2))

        # Candidate crops: detected boxes + automatic left/right split of any wide merged box (overlapping cluster recovery!)
        candidate_imgs = [c["crop"] for c in crops]
        for c in crops:
            cw, ch = c["crop"].size
            if cw > ch * 1.15:
                candidate_imgs.append(c["crop"].crop((0, 0, int(cw * 0.62), ch)))
                candidate_imgs.append(c["crop"].crop((int(cw * 0.38), 0, cw, ch)))
        crop_vecs = vis_enc.embed(candidate_imgs)
        sim_mat = crop_vecs @ g_vecs.T  # [num_crops, G]
        top2 = np.argsort(-sim_mat.max(axis=0), kind="stable")[:2]
        n_correct = int(gold_a in top2) + int(gold_b in top2)
        scene_top2_hits += n_correct
        scene_top2_both += int(n_correct == 2)

        # Each target brand is identified if ANY separated crop ranks it at Top-1 / Top-5!
        best_rank_a = min(int(np.where(np.argsort(-sim_mat[k]) == gold_a)[0][0]) + 1 for k in range(len(candidate_imgs)))
        best_rank_b = min(int(np.where(np.argsort(-sim_mat[k]) == gold_b)[0][0]) + 1 for k in range(len(candidate_imgs)))
        inst_r1 += int(best_rank_a == 1) + int(best_rank_b == 1)
        inst_r5 += int(best_rank_a <= 5) + int(best_rank_b <= 5)
        both_brands_r1 += int(best_rank_a == 1 and best_rank_b == 1)
        both_brands_r5 += int(best_rank_a <= 5 and best_rank_b <= 5)

    print(
        f"  [Suite B-2 Overlapping Two-Logo Composites (n={b2_scenes}, 40 targets)] "
        f"Both boxes separated={both_boxes_separated}/{b2_scenes} ({100*both_boxes_separated/b2_scenes:.1f}%) | "
        f"Instance R@1={inst_r1}/{total_instances} ({100*inst_r1/total_instances:.1f}%) | "
        f"Instance R@5={inst_r5}/{total_instances} ({100*inst_r5/total_instances:.1f}%) | "
        f"BOTH in scene R@1={both_brands_r1}/{b2_scenes} ({100*both_brands_r1/b2_scenes:.1f}%) / R@5={both_brands_r5}/{b2_scenes} ({100*both_brands_r5/b2_scenes:.1f}%)",
        flush=True,
    )

    return {
        "b1_single_real_photo": {
            "n_scenes": b1_n,
            "logo_box_detected_iou40": det_hits,
            "logo_box_detected_pct": round(100.0 * det_hits / b1_n, 1),
            "raw_photo_r1_pct": round(100.0 * raw_r1 / b1_n, 1),
            "raw_photo_r5_pct": round(100.0 * raw_r5 / b1_n, 1),
            "gated_logo_r1_pct": round(100.0 * gated_r1 / b1_n, 1),
            "gated_logo_r5_pct": round(100.0 * gated_r5 / b1_n, 1),
        },
        "b2_overlapping_multi_logo_real_photo": {
            "n_scenes": b2_scenes,
            "total_brand_instances": total_instances,
            "both_boxes_separated": both_boxes_separated,
            "both_boxes_separated_pct": round(100.0 * both_boxes_separated / b2_scenes, 1),
            "instance_r1_pct": round(100.0 * inst_r1 / total_instances, 1),
            "instance_r5_pct": round(100.0 * inst_r5 / total_instances, 1),
            "both_brands_r1_pct": round(100.0 * both_brands_r1 / b2_scenes, 1),
            "both_brands_r5_pct": round(100.0 * both_brands_r5 / b2_scenes, 1),
            "distinct_box_match_scenes": distinct_box_scenes,
            "gallery_top2_correct_instances": scene_top2_hits,
            "gallery_top2_both_correct_scenes": scene_top2_both,
        },
    }, router_real_photos


def tiled_photo_crops(logo_gate, scene, baseline):
    """Add up to four distinct detections from overlapping, higher-scale views."""
    width, height = scene.size
    tile_w, tile_h = round(0.65 * width), round(0.65 * height)
    proposals = []
    for left in (0, width - tile_w):
        for top in (0, height - tile_h):
            tile = scene.crop((left, top, left + tile_w, top + tile_h))
            for crop in logo_gate.extract_logo_crops(tile, box_threshold=0.22):
                if crop["source"] != "zero_shot_detector":
                    continue
                x0, y0, x1, y1 = crop["box"]
                if (left and x0 <= 2 or top and y0 <= 2
                        or left + tile_w < width and x1 >= tile_w - 2
                        or top + tile_h < height and y1 >= tile_h - 2):
                    continue
                proposals.append({**crop, "box": [left + x0, top + y0, left + x1, top + y1]})
    kept_boxes = [crop["box"] for crop in baseline if crop["source"] == "zero_shot_detector"]
    added = []
    for crop in sorted(proposals, key=lambda crop: -crop["score"]):
        if all(box_iou(crop["box"], box) < 0.6 for box in kept_boxes):
            kept_boxes.append(crop["box"])
            added.append(crop)
            if len(added) == 4:
                break
    return added


def run_projective_photo_suite(vis_enc, logo_gate, manifest, image_root, g_vecs, brand_to_gidx, *, tiled=False):
    """Use query variants distinct from the registration raster and include absent marks."""
    rng = np.random.default_rng(1701)
    bgs = load_real_backgrounds()
    gallery_pixels = {r["pixel_sha"] for r in manifest["records"] if r["role"] == "gallery"}
    known, absent = {}, {}
    for row in manifest["records"]:
        if row["split"] == "test" and row["pixel_sha"] not in gallery_pixels:
            if row.get("is_absent_brand"):
                absent.setdefault(row["brand_id"], row)
            elif row["role"] == "query" and row["brand_id"] in brand_to_gidx:
                known.setdefault(row["brand_id"], row)
    if len(known) < 24 or len(absent) < 12:
        raise ValueError("Projective photo suite needs 24 registered and 12 absent test brands.")
    threshold = vis_enc.calibrator.threshold_fpr05
    counts = {}
    times = {"full_frame_gate_ms": [], "additional_tile_pass_ms": []}
    for offset, area in enumerate((0.03, 0.05, 0.08)):
        registered = list(known.values())[8 * offset:8 * (offset + 1)]
        unregistered = list(absent.values())[4 * offset:4 * (offset + 1)]
        modes = ["raw", "always_gated", "routed", "dual_low_confidence"]
        if tiled:
            modes.append("full_frame_and_tiles")
        metrics = {mode: dict.fromkeys(("box_hits", "correct_r1", "correct_accepted", "absent_accepted", "routed_to_gate"), 0)
                   for mode in modes}
        for row in registered + unregistered:
            gold = brand_to_gidx.get(row["brand_id"])
            with Image.open(image_root / row["rel_path"]) as logo:
                scene, box = project_badge(sample_photo_crop(bgs, rng), logo, rng, area)
            decision = route_input_image(scene)
            raw = (vis_enc.embed([scene]) @ g_vecs.T)[0]
            t0 = time.perf_counter()
            crops = logo_gate.extract_logo_crops(scene, box_threshold=0.22)
            gated = (vis_enc.embed([c["crop"] for c in crops]) @ g_vecs.T).max(axis=0)
            times["full_frame_gate_ms"].append(1000 * (time.perf_counter() - t0))
            hit = any(c["source"] == "zero_shot_detector" and box_iou(c["box"], box) >= 0.40 for c in crops)
            photo = decision.route == "real_photo"
            dual = decision.confidence < 0.75
            results = [
                ("raw", raw, False, False), ("always_gated", gated, True, hit),
                ("routed", gated if photo else raw, photo, hit and photo),
                ("dual_low_confidence", np.maximum(raw, gated) if dual else (gated if photo else raw), dual or photo, hit and (dual or photo)),
            ]
            if tiled:
                t0 = time.perf_counter()
                crops_added = tiled_photo_crops(logo_gate, scene, crops)
                tile_scores = gated
                if crops_added:
                    extra = vis_enc.embed([c["crop"] for c in crops_added]) @ g_vecs.T
                    tile_scores = np.maximum(gated, extra.max(axis=0))
                times["additional_tile_pass_ms"].append(1000 * (time.perf_counter() - t0))
                tile_hit = hit or any(box_iou(c["box"], box) >= 0.40 for c in crops_added)
                results.append(("full_frame_and_tiles", tile_scores, True, tile_hit))
            for mode, result, uses_gate, detected in results:
                pred = int(result.argmax())
                accepted = result[pred] >= threshold
                metrics[mode]["routed_to_gate"] += int(uses_gate)
                if gold is None:
                    metrics[mode]["absent_accepted"] += int(accepted)
                else:
                    metrics[mode]["box_hits"] += int(detected)
                    metrics[mode]["correct_r1"] += int(pred == gold)
                    metrics[mode]["correct_accepted"] += int(pred == gold and accepted)
        counts[f"area_{int(area * 100)}pct"] = {"known": len(registered), "absent": len(unregistered), "modes": metrics}
    return {"threshold": threshold, "bins": counts,
            "median_ms": {name: round(float(np.median(values)), 2) for name, values in times.items() if values}}


def run_suite_c(unseen_rows: list[dict], image_root: Path, real_photos: list[Image.Image]) -> dict:
    """Suite C: 150-image Input Auto-Router benchmark with 3x3 confusion matrix."""
    classes = ("clean_logo", "design_drawing", "real_photo")
    cm = {gt: {pr: 0 for pr in classes} for gt in classes}

    # 60 clean digital logos (from unseen test brands + gallery)
    clean_count = 0
    for row in unseen_rows[:60]:
        with Image.open(image_root / row["rel_path"]) as im:
            pred = route_input_image(im).route
        cm["clean_logo"][pred] += 1
        clean_count += 1

    # 40 B&W design patent line drawings (CAD geometric drawings + edge-traced product outlines)
    for i in range(40):
        img = Image.new("RGB", (320, 320), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        mode = i % 4
        if mode == 0:
            draw.rounded_rectangle([85, 65, 235, 265], radius=24, outline=(12, 12, 12), width=3)
            draw.rectangle([130, 35, 190, 65], outline=(12, 12, 12), width=3)
        elif mode == 1:
            draw.ellipse([65, 65, 255, 255], outline=(15, 15, 15), width=3)
            draw.ellipse([110, 110, 210, 210], outline=(15, 15, 15), width=2)
        elif mode == 2:
            draw.polygon([(160, 50), (260, 240), (60, 240)], outline=(10, 10, 10), width=3)
            draw.line([160, 50, 160, 240], fill=(10, 10, 10), width=2)
        else:
            with Image.open(image_root / unseen_rows[i % len(unseen_rows)]["rel_path"]) as im:
                img = to_design_edge_image(im, target_side=320)
        pred = route_input_image(img).route
        cm["design_drawing"][pred] += 1

    # 50 real-world photographs from Suite B
    for scene in real_photos[:50]:
        pred = route_input_image(scene).route
        cm["real_photo"][pred] += 1

    total = sum(sum(row.values()) for row in cm.values())
    correct = sum(cm[c][c] for c in classes)
    print(f"  [Suite C - Input Auto-Router (n={total})] Accuracy={correct}/{total} ({100*correct/total:.1f}%) | CM={cm}", flush=True)
    return {"total": total, "correct": correct, "accuracy_pct": round(100.0 * correct / total, 1), "confusion_matrix": cm}


def run_suite_d(hf_cache: Path, device: str = "auto") -> dict:
    """Suite D: 96-case Phonetic (60 pairs) + NCL 13-2026 (20 cases) + Article 33 Distinctiveness (16 cases)."""
    pos_pairs = [
        ("HOTWIDE", "주식회사 핫와이드 코리아"), ("STARBUCKS", "스타벅스 커피"), ("COFFEE", "코피 스튜디오"),
        ("KAFE", "CAFE"), ("PHARMACY", "FARMACY"), ("삼성", "SAMSUNG"), ("신라", "실라"),
        ("Dang Quang", "Đăng Quang"), ("APPLE", "애플 코리아"), ("DOCKER", "도커 랩스"),
        ("NAVER", "네이버 주식회사"), ("KAKAO", "카카오 그룹"), ("GOOGLE", "구글 코리아"),
        ("NIKE", "나이키 스토어"), ("ADIDAS", "아디다스 오피셜"), ("PUMA", "퓨마 샵"),
        ("SONY", "소니 인터내셔널"), ("CANON", "캐논 코리아"), ("ORACLE", "오라클 랩스"),
        ("STRIPE", "스트라이프"), ("CLOUDFLARE", "클라우드플레어"), ("FIGMA", "피그마 스튜디오"),
        ("NOTION", "노션 랩"), ("GITHUB", "깃허브"), ("TESLA", "테슬라 코리아"),
        ("HYUNDAI", "현대 그룹"), ("LOTTE", "롯데 마트"), ("COUPANG", "쿠팡 주식회사"),
        ("PHOENIX", "피닉스"), ("CYBER", "사이버"),
    ]
    neg_pairs = [
        ("HOTWIDE", "COLDNARROW"), ("STARBUCKS", "MOONDOLLAR"), ("APPLE", "ORANGE"), ("삼성", "LG전자"),
        ("DOCKER", "KUBERNETES"), ("NAVER", "KAKAO"), ("커피", "자동차"), ("신라", "백제"),
        ("NIKE", "REEBOK"), ("ADIDAS", "NEWBALANCE"), ("GOOGLE", "YAHOO"), ("SONY", "PANASONIC"),
        ("TESLA", "TOYOTA"), ("FIGMA", "SKETCH"), ("NOTION", "OBSIDIAN"), ("GITHUB", "BITBUCKET"),
        ("STRIPE", "PAYPAL"), ("ORACLE", "POSTGRES"), ("CANON", "NIKON"), ("PUMA", "ASICS"),
        ("COUPANG", "AMAZON"), ("LOTTE", "SHINSEGAE"), ("HYUNDAI", "VOLVO"), ("PHOENIX", "DRAGON"),
        ("CYBER", "ANALOG"), ("CLOUDFLARE", "AKAMAI"), ("핫와이드", "블루오션"), ("스타벅스", "투썸플레이스"),
        ("애플", "바나나"), ("네이버", "다음"),
    ]
    tp = fp = fn = tn = 0
    missed_pos = []
    false_pos = []
    for a, b in pos_pairs:
        q = normalize_name(a)
        res = match_name(q, latin_fold(q), b)
        hit = res is not None and res[1] >= 0.75
        tp += int(hit)
        fn += int(not hit)
        if not hit:
            missed_pos.append((a, b, res))
    for a, b in neg_pairs:
        q = normalize_name(a)
        res = match_name(q, latin_fold(q), b)
        hit = res is not None and res[1] >= 0.75
        fp += int(hit)
        tn += int(not hit)
        if hit:
            false_pos.append((a, b, res))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    print(f"  [Suite D-1 Phonetic/Dominant (n=60)] P={prec:.3f} R={rec:.3f} F1={f1:.3f} (TP={tp}/30, FP={fp}/30)", flush=True)

    text_enc = MultilingualTextEncoder("e5-small", cache_dir=hf_cache, device=device)
    goods_rec = NiceGoodsRecommender(text_encoder=text_enc)
    goods_cases = [
        ("반려동물 강아지 수제 간식 온라인 쇼핑몰", {31, 35}),
        ("선글라스 및 광학 안경 제조", {10}),
        ("구급차 및 소방 긴급구조차량", {12}),
        ("AI 클라우드 SaaS 플랫폼 개발", {42, 9}),
        ("특허 상표 분쟁 모니터링 법률 서비스", {45}),
        ("천연 스킨케어 세럼 화장품", {3}),
        ("스페셜티 커피 원두 베이커리 카페", {30, 43}),
        ("혀클리너 및 텀블러 주방용기", {21}),
        ("비타민 유산균 건강기능식품 의약품", {5}),
        ("모바일 앱 소프트웨어 다운로드 반도체", {9}),
        ("반지 목걸이 귀금속 주얼리 시계", {14}),
        ("가죽 백팩 핸드백 여행용 캐리어", {18}),
        ("운동복 티셔츠 아웃도어 신발 의류", {25}),
        ("김치 닭가슴살 밀키트 가공식품", {29}),
        ("핀테크 간편결제 송금 자산관리 금융", {36}),
        ("온라인 강의 어학원 교육 출판", {41}),
        ("피부과 치과 동물병원 의료서비스", {44}),
        ("이커머스 도소매 프랜차이즈 광고 마케팅", {35}),
        ("전기차 드론 자율주행 모빌리티", {12}),
        ("디저트 케이크 초콜릿 소스 제조", {30}),
    ]
    g_top1 = g_top3 = 0
    for desc, exp in goods_cases:
        recs = [r["nice_class"] for r in goods_rec.recommend(desc, top_k=3)]
        g_top1 += int(recs[0] in exp)
        g_top3 += int(bool(set(recs) & exp))
    print(f"  [Suite D-2 NCL 13-2026 Goods (n=20)] Top-1={g_top1}/20 ({100*g_top1/20:.1f}%), Top-3={g_top3}/20 ({100*g_top3/20:.1f}%)", flush=True)

    dist_cases = [
        ("맛있는 김치", "HIGH_REFUSAL_RISK"), ("서울 프리미엄 커피 카페", "HIGH_REFUSAL_RISK"),
        ("BEST QUALITY KOREA SHOP", "HIGH_REFUSAL_RISK"), ("신선한 국산 유기농 음식", "HIGH_REFUSAL_RISK"),
        ("빠른 택배 배송 서비스", "HIGH_REFUSAL_RISK"), ("강남 최고급 뷰티 클리닉", "HIGH_REFUSAL_RISK"),
        ("SUPER SMART TECH LAB", "HIGH_REFUSAL_RISK"), ("원조 전통 수제 베이커리", "HIGH_REFUSAL_RISK"),
        ("핫와이드 특허법률사무소", "DISTINCTIVE"), ("아이피휴면", "DISTINCTIVE"),
        ("NAVER CLOUD", "DISTINCTIVE"), ("쿠팡 로켓", "DISTINCTIVE"),
        ("스타벅스", "DISTINCTIVE"), ("도커", "DISTINCTIVE"),
        ("무신사", "DISTINCTIVE"), ("토스페이먼츠", "DISTINCTIVE"),
    ]
    d_ok = sum(int(check_distinctiveness(n).status == exp) for n, exp in dist_cases)
    print(f"  [Suite D-3 Article 33 Distinctiveness (n=16)] Accuracy={d_ok}/16 ({100*d_ok/16:.1f}%)", flush=True)

    return {
        "phonetic_dominant": {
            "n_pos": len(pos_pairs), "n_neg": len(neg_pairs),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "missed_positives_sample": [m[:2] for m in missed_pos[:6]],
            "false_positives": [f[:2] for f in false_pos],
        },
        "ncl_13_2026_goods": {
            "total": len(goods_cases), "top1": g_top1, "top3": g_top3,
            "top1_pct": round(100.0 * g_top1 / len(goods_cases), 1),
            "top3_pct": round(100.0 * g_top3 / len(goods_cases), 1),
        },
        "distinctiveness_art33": {"total": len(dist_cases), "correct": d_ok, "accuracy_pct": round(100.0 * d_ok / len(dist_cases), 1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive Hotwide v4 stress benchmark.")
    parser.add_argument("--lora-dir", type=Path, default=Path(".lab/models/trademark-lora-v4"))
    parser.add_argument("--output", type=Path, default=Path("docs/comprehensive-v4-stress-benchmark.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--single-item-batchnorm", action="store_true",
                        help="Compare v4 with evaluation BatchNorm on singleton batches (separate model version).")
    parser.add_argument("--projective-photo", action="store_true", help="Add projective photos and measured raster occlusion.")
    parser.add_argument("--photo-tiles", action="store_true", help="Compare a tiled detector pass on projective photo cases.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    hf_cache = Path(".lab/hf-cache")
    lora_dir = args.lora_dir
    manifest = json.loads(Path("data/brand_catalog_manifest.json").read_text(encoding="utf-8"))
    image_root = Path(".lab/datasets/brands/images")

    leakage = audit_leakage(manifest)
    if not leakage["leakage_free"]:
        raise RuntimeError(f"Data leakage detected: {leakage}")
    verify_manifest_images(manifest, image_root)

    records = manifest["records"]
    gallery = [r for r in records if r["role"] == "gallery" and not r.get("is_absent_brand")]
    unseen_gallery = [r for r in gallery if r["split"] == "test"]
    print(f"Loaded {len(gallery)} full gallery brands | {len(unseen_gallery)} completely unseen test brands (leakage_free=True)", flush=True)

    vis_enc = PluggableVisualEncoder("trademark-lora", checkpoint_dir=lora_dir, cache_dir=hf_cache,
                                     device=args.device, single_item_batchnorm=args.single_item_batchnorm)
    logo_gate = OpenLogoGate(cache_dir=hf_cache, device=args.device)

    suite_a = run_suite_a(vis_enc, gallery, unseen_gallery, image_root)
    g_vecs = suite_a.pop("_g_vecs")
    brand_to_gidx = suite_a.pop("_brand_to_gidx")

    suite_b, router_real_photos = run_suite_b(vis_enc, logo_gate, unseen_gallery, image_root, g_vecs, brand_to_gidx)
    suite_c = run_suite_c(unseen_gallery, image_root, router_real_photos)
    suite_d = run_suite_d(hf_cache, args.device)
    clear_device_cache()

    report = {
        "leakage_audit": leakage,
        "checkpoint_version": vis_enc.version,
        "device": f"{vis_enc.runtime.backend}:{vis_enc.runtime.device_name}",
        "total_test_cases": suite_a["total_queries"] + suite_b["b1_single_real_photo"]["n_scenes"] + suite_b["b2_overlapping_multi_logo_real_photo"]["total_brand_instances"] + suite_c["total"] + 96,
        "suite_a_deformations": suite_a,
        "suite_b_real_photos_and_overlap": suite_b,
        "suite_c_input_router": suite_c,
        "suite_d_text_goods_distinctiveness": suite_d,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if args.projective_photo or args.photo_tiles:
        report["projective_photo"] = run_projective_photo_suite(
            vis_enc, logo_gate, manifest, image_root, g_vecs, brand_to_gidx, tiled=args.photo_tiles,
        )
        report["measured_raster_occlusion"] = run_raster_occlusion(vis_enc, manifest, image_root, g_vecs, brand_to_gidx)
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {report['elapsed_sec']}s -> saved {out_path} (Total cases={report['total_test_cases']})", flush=True)


if __name__ == "__main__":
    main()
