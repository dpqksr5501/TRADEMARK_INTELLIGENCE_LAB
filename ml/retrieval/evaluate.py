"""Rigorous evaluation & leakage audit for trademark retrieval on the sealed brand-disjoint test split.

Measures:
- Data leakage check (brand overlap, identical pixel SHA overlap across train/val/test)
- Recall@1, Recall@5, Recall@10, mAP on unseen test brands (broken down by variant: stacked, icon, monochrome, inverted)
- Stress tests on unseen queries (rotated 20 deg, inverted color)
- Unregistered ('absent') brand False-Positive Rate (FPR) at raw 0.90 vs calibrated FPR@5% threshold
- AUROC separating true brand matches from hardest negatives & absent brands
- Stage-2 Dense Patch MaxSim Re-ranking uplift
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

from ..runtime import clear_device_cache
from .encoders import PluggableVisualEncoder
from .reranker import prepare_salient_patches, prepared_patch_maxsim


def audit_leakage(manifest: dict) -> dict:
    records = manifest["records"]
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    pixels_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in records:
        by_split[r["split"]].add(r["brand_id"])
        pixels_by_split[r["split"]].add(r["pixel_sha"])

    brand_leaks = {
        "train_val": len(by_split["train"] & by_split["val"]),
        "train_test": len(by_split["train"] & by_split["test"]),
        "val_test": len(by_split["val"] & by_split["test"]),
    }
    pixel_leaks = {
        "train_val": len(pixels_by_split["train"] & pixels_by_split["val"]),
        "train_test": len(pixels_by_split["train"] & pixels_by_split["test"]),
        "val_test": len(pixels_by_split["val"] & pixels_by_split["test"]),
    }
    clean = all(v == 0 for v in brand_leaks.values()) and all(v == 0 for v in pixel_leaks.values())
    return {"leakage_free": clean, "brand_overlaps": brand_leaks, "pixel_overlaps": pixel_leaks}


def load_images(rows: list[dict], image_root: Path, transform=None) -> list[Image.Image]:
    imgs = []
    for r in rows:
        with Image.open(image_root / r["rel_path"]) as im:
            rgb = im.convert("RGB")
            imgs.append(transform(rgb) if transform else rgb)
    return imgs


def verify_manifest_images(manifest: dict, image_root: Path) -> None:
    """Fail when the local images differ from the inputs covered by the split audit."""
    for row in manifest["records"]:
        path = image_root / row["rel_path"]
        with Image.open(path) as image:
            pixel_sha = sha256(image.convert("RGB").tobytes()).hexdigest()
            if list(image.size) != row["size"] or pixel_sha != row["pixel_sha"]:
                raise ValueError(f"Image differs from benchmark manifest: {path}")


def evaluate_encoder(
    name: str,
    encoder: PluggableVisualEncoder,
    manifest: dict,
    image_root: Path,
    *,
    rerank_top_k: int = 15,
    rerank_weight: float = 0.35,
    batch_size: int = 24,
) -> dict:
    records = manifest["records"]
    # Build a realistic gallery: ALL registered (non-absent) gallery logos across train+val+test
    # so test queries must find their match amidst the full multi-hundred brand registry!
    gallery = [r for r in records if r["role"] == "gallery" and not r.get("is_absent_brand")]
    test_queries = [r for r in records if r["split"] == "test" and r["role"] == "query" and not r.get("is_absent_brand")]
    absent_queries = [r for r in records if r["split"] == "test" and r.get("is_absent_brand")]

    g_imgs = load_images(gallery, image_root)
    q_imgs = load_images(test_queries, image_root)
    a_imgs = load_images(absent_queries, image_root)

    t0 = time.perf_counter()
    g_vecs, g_patches = encoder.embed_with_patches(g_imgs, batch_size=batch_size)
    t_gallery = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_vecs, q_patches = encoder.embed_with_patches(q_imgs, batch_size=batch_size)
    t_query = time.perf_counter() - t1
    a_vecs = encoder.embed(a_imgs, batch_size=batch_size)

    brand_to_gidx = {r["brand_id"]: i for i, r in enumerate(gallery)}
    sim = q_vecs @ g_vecs.T

    def summarize_ranks(sim_matrix: np.ndarray, rows: list[dict]):
        r1 = r5 = r10 = 0
        ap_sum = 0.0
        pos_scores = []
        hard_neg_scores = []
        by_variant: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            gold = brand_to_gidx.get(row["brand_id"])
            if gold is None:
                continue
            scores = sim_matrix[i]
            order = np.argsort(-scores)
            rank = int(np.where(order == gold)[0][0]) + 1
            r1 += int(rank == 1)
            r5 += int(rank <= 5)
            r10 += int(rank <= 10)
            ap_sum += 1.0 / rank
            pos_scores.append(float(scores[gold]))
            mask = np.ones(len(scores), dtype=bool)
            mask[gold] = False
            hard_neg_scores.append(float(scores[mask].max()))
            by_variant.setdefault(row["variant"], []).append(rank)
        n = max(1, len(pos_scores))
        variant_r1 = {
            v: {"top1": sum(rk == 1 for rk in rks), "top5": sum(rk <= 5 for rk in rks), "n": len(rks),
                "top1_pct": round(100.0 * sum(rk == 1 for rk in rks) / len(rks), 1)}
            for v, rks in sorted(by_variant.items())
        }
        return {
            "n_queries": len(pos_scores),
            "recall@1": round(r1 / n, 4),
            "recall@5": round(r5 / n, 4),
            "recall@10": round(r10 / n, 4),
            "mrr": round(ap_sum / n, 4),
            "pos_mean": round(float(np.mean(pos_scores)), 4),
            "hard_neg_mean": round(float(np.mean(hard_neg_scores)), 4),
            "by_variant": variant_r1,
            "_pos": pos_scores,
            "_hneg": hard_neg_scores,
        }

    stage1 = summarize_ranks(sim, test_queries)

    # Stage-2 Dense Patch MaxSim Re-ranking over top-K candidates
    reranked_sim = sim.copy()
    if rerank_top_k > 1 and g_patches and q_patches:
        t_rr = time.perf_counter()
        prepared_gallery = [prepare_salient_patches(grid) for grid in g_patches]
        del g_patches
        for i in range(len(test_queries)):
            top_cands = np.argsort(-sim[i])[:rerank_top_k]
            query = prepare_salient_patches(q_patches[i])
            for cidx in top_cands:
                patch_score, _, _ = prepared_patch_maxsim(query, prepared_gallery[cidx])
                reranked_sim[i, cidx] = (1.0 - rerank_weight) * sim[i, cidx] + rerank_weight * patch_score
        rerank_ms = round(1000.0 * (time.perf_counter() - t_rr) / max(1, len(test_queries)), 2)
        stage2 = summarize_ranks(reranked_sim, test_queries)
    else:
        rerank_ms = 0.0
        stage2 = stage1

    # Stress test: 20-degree rotation + color inversion on a subset of unseen icon queries
    stress_rows = [r for r in test_queries if r["variant"].startswith("icon")][:40]
    if stress_rows:
        rot_imgs = load_images(
            stress_rows, image_root, transform=lambda im: im.rotate(20, resample=Image.Resampling.BICUBIC, fillcolor="white")
        )
        inv_imgs = load_images(stress_rows, image_root, transform=lambda im: ImageOps.invert(im))
        rot_res = summarize_ranks(encoder.embed(rot_imgs, batch_size=batch_size) @ g_vecs.T, stress_rows)
        inv_res = summarize_ranks(encoder.embed(inv_imgs, batch_size=batch_size) @ g_vecs.T, stress_rows)
        stress = {
            "rotated_20deg_recall@1": rot_res["recall@1"],
            "rotated_20deg_recall@5": rot_res["recall@5"],
            "inverted_color_recall@1": inv_res["recall@1"],
            "inverted_color_recall@5": inv_res["recall@5"],
            "n_stress": len(stress_rows),
        }
    else:
        stress = {}

    # Absent (unregistered) brand false-positive analysis & AUROC
    absent_max_scores = (a_vecs @ g_vecs.T).max(axis=1) if len(a_vecs) else np.array([], dtype=np.float32)
    pos_scores = np.asarray(stage1.pop("_pos"), dtype=np.float64)
    hneg_scores = np.asarray(stage1.pop("_hneg"), dtype=np.float64)
    stage2.pop("_pos", None)
    stage2.pop("_hneg", None)

    all_neg = np.concatenate([hneg_scores, absent_max_scores]) if len(absent_max_scores) else hneg_scores
    auroc = float(roc_auc_score(
        np.concatenate([np.ones(len(pos_scores)), np.zeros(len(all_neg))]),
        np.concatenate([pos_scores, all_neg]),
    ))
    thr_cal = encoder.calibrator.threshold_fpr05
    absent_fpr_090 = float((absent_max_scores >= 0.90).mean()) if len(absent_max_scores) else 0.0
    absent_fpr_cal = float((absent_max_scores >= thr_cal).mean()) if len(absent_max_scores) else 0.0
    pos_tpr_cal = float((pos_scores >= thr_cal).mean()) if len(pos_scores) else 0.0
    accepted_correct = (sim.argmax(axis=1) == [brand_to_gidx[row["brand_id"]] for row in test_queries]) & (sim.max(axis=1) >= thr_cal)

    # Compute Recall at exact 5% FPR on absent brands (threshold-independent operating point)
    if len(absent_max_scores):
        thr_empirical_05 = float(np.quantile(absent_max_scores, 0.95))
        tpr_at_fpr05 = float((pos_scores >= thr_empirical_05).mean())
    else:
        thr_empirical_05 = 0.0
        tpr_at_fpr05 = 0.0

    result = {
        "name": name,
        "version": encoder.version,
        "embed_dim": encoder.embed_dim,
        "device": f"{encoder.runtime.backend}:{encoder.runtime.device_name}",
        "gallery_size": len(gallery),
        "test_queries": len(test_queries),
        "absent_queries": len(absent_queries),
        "stage1": stage1,
        "stage2_patch_rerank": {
            "recall@1": stage2["recall@1"],
            "recall@5": stage2["recall@5"],
            "recall@10": stage2["recall@10"],
            "mrr": stage2["mrr"],
            "rerank_ms_per_query": rerank_ms,
        },
        "stress_tests": stress,
        "calibration_and_fpr": {
            "auroc_pos_vs_hard_and_absent": round(auroc, 4),
            "absent_max_mean": round(float(absent_max_scores.mean()), 4) if len(absent_max_scores) else 0.0,
            "absent_fpr_at_raw_0.90": round(absent_fpr_090, 4),
            "calibrated_threshold_fpr05": round(thr_cal, 4),
            "absent_fpr_at_calibrated": round(absent_fpr_cal, 4),
            "true_positive_rate_at_calibrated": round(pos_tpr_cal, 4),
            "correct_top1_accept_rate_at_calibrated": round(float(accepted_correct.mean()), 4),
            "tpr_at_empirical_5pct_absent_fpr": round(tpr_at_fpr05, 4),
            "empirical_5pct_threshold": round(thr_empirical_05, 4),
        },
        "latency": {
            "gallery_embed_sec": round(t_gallery, 2),
            "ms_per_query_embed": round(1000.0 * t_query / max(1, len(test_queries)), 2),
        },
    }
    clear_device_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trademark retrieval encoders on sealed holdout test set.")
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--image-root", type=Path, default=Path(".lab/datasets/brands/images"))
    parser.add_argument("--hf-cache", type=Path, default=Path(".lab/hf-cache"))
    parser.add_argument("--lora-dir", type=Path, default=Path(".lab/models/trademark-lora-v4"))
    parser.add_argument("--output", type=Path, default=Path("docs/retrieval-v2-benchmark.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--single-item-batchnorm", action="store_true",
                        help="Compare v4 with evaluation BatchNorm on singleton batches (separate model version).")
    parser.add_argument("--models", nargs="+", default=["dinov2-small", "dinov2-base-reg", "siglip2-base", "trademark-lora"])
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    leakage = audit_leakage(manifest)
    print("Leakage audit:", leakage)
    if not leakage["leakage_free"]:
        raise RuntimeError(f"Data leakage detected: {leakage}")
    verify_manifest_images(manifest, args.image_root)

    reports = []
    for key in args.models:
        if key == "trademark-lora":
            if not (args.lora_dir / "trademark_meta.json").exists():
                raise FileNotFoundError(f"LoRA checkpoint not found at {args.lora_dir}")
            enc = PluggableVisualEncoder("trademark-lora", checkpoint_dir=args.lora_dir, cache_dir=args.hf_cache,
                                         device=args.device, single_item_batchnorm=args.single_item_batchnorm)
        else:
            enc = PluggableVisualEncoder(key, cache_dir=args.hf_cache, device=args.device)
        res = evaluate_encoder(key, enc, manifest, args.image_root)
        reports.append(res)
        print(
            f"[{key}] R@1={res['stage1']['recall@1']:.3f} -> RR R@1={res['stage2_patch_rerank']['recall@1']:.3f} | "
            f"R@5={res['stage2_patch_rerank']['recall@5']:.3f} | AUROC={res['calibration_and_fpr']['auroc_pos_vs_hard_and_absent']:.4f} | "
            f"TPR@5%FPR={res['calibration_and_fpr']['tpr_at_empirical_5pct_absent_fpr']:.3f} | "
            f"rot20 R@1={res['stress_tests'].get('rotated_20deg_recall@1', 0):.3f}",
            flush=True,
        )

    payload = {"leakage_audit": leakage, "models": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark report -> {args.output}")


if __name__ == "__main__":
    main()
