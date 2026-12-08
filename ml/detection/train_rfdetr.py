"""Fine-tune an NMS-free DETR model (RT-DETR / RF-DETR, Apache-2.0) on Vienna figurative trademark objects.

Why DETR instead of YOLO for trademarks:
1. NMS-free bipartite Hungarian matching preserves concentric & overlapping figurative components
   (e.g., star inside ring, crown overlapping shield) that YOLO's box-IoU NMS discards.
2. Evaluates strictly on a cross-family holdout (trained on Lucide icons, tested on unseen Tabler icons
   + unsupported negative icons) so accuracy reflects true shape generalization rather than memorization.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from ..datasets.vienna import VIENNA_CATEGORIES
from ..licenses import require_commercial_safe
from ..runtime import amp_context, clear_device_cache, seed_everything, select_device


DEFAULT_DETECTOR_HF = "PekingU/rtdetr_v2_r50vd"
FALLBACK_DETECTOR_HF = "ustc-community/dfine-medium-obj2coco"


class ViennaCocoDataset(Dataset):
    def __init__(self, ann_path: Path, image_dir: Path, *, drop_empty: bool = False):
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
        self.image_dir = image_dir
        self.anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in payload["annotations"]:
            self.anns_by_img[ann["image_id"]].append(ann)
        if drop_empty:
            self.images = [im for im in payload["images"] if len(self.anns_by_img.get(im["id"], [])) > 0]
        else:
            self.images = payload["images"]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        with Image.open(self.image_dir / info["file_name"]) as im:
            rgb = im.convert("RGB")
        anns = self.anns_by_img.get(info["id"], [])
        # HuggingFace DETR processor expects 0-indexed category_id matching id2label.
        formatted = [
            {
                "id": a["id"],
                "image_id": info["id"],
                "category_id": int(a["category_id"]) - 1,
                "bbox": a["bbox"],
                "area": a["area"],
                "iscrowd": 0,
            }
            for a in anns
        ]
        target = {"image_id": info["id"], "annotations": formatted}
        return rgb, target, info


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x1, y1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_detector(model, processor, dataset: ViennaCocoDataset, runtime, threshold: float = 0.35, batch_size: int = 8) -> dict:
    """Measure object recall, precision, F1, overlapping-pair both-hit rate, and negative-scene false positives."""
    model.eval()
    tp = fp = fn = 0
    neg_fp = 0
    neg_scenes = 0
    overlap_total = 0
    overlap_both_hit = 0
    per_class: dict[str, dict[str, int]] = {c.slug: {"tp": 0, "gt": 0, "pred": 0} for c in VIENNA_CATEGORIES}
    id_to_slug = {c.id - 1: c.slug for c in VIENNA_CATEGORIES}

    t0 = time.perf_counter()
    for start in range(0, len(dataset), batch_size):
        batch = [dataset[i] for i in range(start, min(len(dataset), start + batch_size))]
        imgs = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        infos = [b[2] for b in batch]

        inputs = processor(images=imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(runtime.device)
        with torch.inference_mode(), amp_context(runtime):
            outputs = model(pixel_values=pixel_values)
        target_sizes = torch.tensor([[im.height, im.width] for im in imgs], device=runtime.device)
        decoded = processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=target_sizes)

        for pred, tgt, info in zip(decoded, targets, infos):
            p_boxes = pred["boxes"].float().cpu().numpy()
            p_labels = pred["labels"].cpu().numpy()
            p_scores = pred["scores"].float().cpu().numpy()
            order = np.argsort(-p_scores)
            p_boxes, p_labels, p_scores = p_boxes[order], p_labels[order], p_scores[order]

            if info.get("is_negative"):
                neg_scenes += 1
                neg_fp += len(p_boxes)
                continue

            gt_anns = tgt["annotations"]
            gt_boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                                 for a in gt_anns], dtype=np.float32) if gt_anns else np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.array([a["category_id"] for a in gt_anns], dtype=np.int64)
            for gl in gt_labels:
                per_class[id_to_slug[int(gl)]]["gt"] += 1
            for pl in p_labels:
                if int(pl) in id_to_slug:
                    per_class[id_to_slug[int(pl)]]["pred"] += 1

            matched_gt = set()
            for pb, pl in zip(p_boxes, p_labels):
                best_j = -1
                best_iou = 0.50
                for j, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                    if j in matched_gt or int(gl) != int(pl):
                        continue
                    iou = box_iou_xyxy(pb, gb)
                    if iou >= best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0:
                    matched_gt.add(best_j)
                    tp += 1
                    per_class[id_to_slug[int(pl)]]["tp"] += 1
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)

            for i_idx, j_idx in info.get("overlap_pairs", []):
                if i_idx < len(gt_boxes) and j_idx < len(gt_boxes):
                    overlap_total += 1
                    if i_idx in matched_gt and j_idx in matched_gt:
                        overlap_both_hit += 1

    elapsed = time.perf_counter() - t0
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "overlap_pairs_both_hit": f"{overlap_both_hit}/{overlap_total}",
        "overlap_both_hit_rate": round(overlap_both_hit / max(1, overlap_total), 4),
        "negative_scenes_fp": neg_fp,
        "negative_scenes_count": neg_scenes,
        "ms_per_image": round(1000.0 * elapsed / max(1, len(dataset)), 2),
        "per_class": per_class,
    }


def load_detector_model(model_id: str, id2label: dict[int, str], label2id: dict[str, int], cache_dir: Path | None):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    require_commercial_safe(model_id)
    kwargs = {"cache_dir": str(cache_dir) if cache_dir else None, "trust_remote_code": False}
    processor = AutoImageProcessor.from_pretrained(model_id, **kwargs)
    model = AutoModelForObjectDetection.from_pretrained(
        model_id,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        use_safetensors=True,
        **kwargs,
    )
    return processor, model


def train_detector(args) -> dict:
    seed_everything(args.seed)
    runtime = select_device(args.device)
    print(f"[det-train] Runtime: {runtime}")

    id2label = {c.id - 1: c.slug for c in VIENNA_CATEGORIES}
    label2id = {c.slug: c.id - 1 for c in VIENNA_CATEGORIES}

    train_ds = ViennaCocoDataset(args.data_dir / "annotations_train.json", args.data_dir / "images/train", drop_empty=True)
    val_ds = ViennaCocoDataset(args.data_dir / "annotations_val.json", args.data_dir / "images/val")
    test_ds = ViennaCocoDataset(args.data_dir / "annotations_test_cross_family.json", args.data_dir / "images/test_cross_family")

    model_id = args.base_model
    require_commercial_safe(model_id)
    try:
        processor, model = load_detector_model(model_id, id2label, label2id, args.hf_cache)
    except Exception as err:
        print(f"[det-train] Could not load {model_id} ({err}); falling back to {FALLBACK_DETECTOR_HF} (Apache-2.0).")
        model_id = FALLBACK_DETECTOR_HF
        processor, model = load_detector_model(model_id, id2label, label2id, args.hf_cache)

    model.to(runtime.device)

    def collate_fn(batch):
        imgs = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        encoding = processor(images=imgs, annotations=targets, return_tensors="pt")
        return encoding

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
        ]
    )
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    best_f1 = -1.0
    history = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for encoding in loader:
            pixel_values = encoding["pixel_values"].to(runtime.device)
            labels = [{k: v.to(runtime.device) for k, v in t.items()} for t in encoding["labels"]]

            optimizer.zero_grad(set_to_none=True)
            with amp_context(runtime):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1

        val_metrics = evaluate_detector(model, processor, val_ds, runtime, threshold=0.40, batch_size=args.batch_size)
        neg_fp_rate = val_metrics["negative_scenes_fp"] / max(1, val_metrics["negative_scenes_count"])
        selection_score = val_metrics["f1"] - 0.05 * neg_fp_rate
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, steps), 4),
            "val_f1": val_metrics["f1"],
            "val_recall": val_metrics["recall"],
            "val_precision": val_metrics["precision"],
            "val_overlap_both_hit": val_metrics["overlap_pairs_both_hit"],
            "val_neg_fp": f"{val_metrics['negative_scenes_fp']}/{val_metrics['negative_scenes_count']}",
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        }
        history.append(row)
        print(
            f"[det] Epoch {epoch:02d}/{args.epochs} | loss={row['train_loss']:.4f} | "
            f"val F1={row['val_f1']:.3f} (P={row['val_precision']:.3f}, R={row['val_recall']:.3f}) | "
            f"overlap={row['val_overlap_both_hit']} | neg_FP={row['val_neg_fp']} | {row['elapsed_sec']}s",
            flush=True,
        )
        if selection_score > best_f1:
            best_f1 = selection_score
            model.save_pretrained(str(args.output_dir))
            processor.save_pretrained(str(args.output_dir))

    # Reload best checkpoint and evaluate on completely unseen cross-family (Tabler) test split.
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    best_proc = AutoImageProcessor.from_pretrained(str(args.output_dir))
    best_model = AutoModelForObjectDetection.from_pretrained(str(args.output_dir)).to(runtime.device)
    test_metrics = evaluate_detector(best_model, best_proc, test_ds, runtime, threshold=0.40, batch_size=args.batch_size)
    test_metrics_prod = evaluate_detector(best_model, best_proc, test_ds, runtime, threshold=0.70, batch_size=args.batch_size)
    print(
        f"[det] Cross-Family Holdout (Tabler, thr=0.40): F1={test_metrics['f1']:.3f} "
        f"(P={test_metrics['precision']:.3f}, R={test_metrics['recall']:.3f}) | "
        f"overlap={test_metrics['overlap_pairs_both_hit']} | neg_FP={test_metrics['negative_scenes_fp']}/{test_metrics['negative_scenes_count']}",
        flush=True,
    )
    print(
        f"[det] Cross-Family Holdout (Tabler, thr=0.70): F1={test_metrics_prod['f1']:.3f} "
        f"(P={test_metrics_prod['precision']:.3f}, R={test_metrics_prod['recall']:.3f}) | "
        f"overlap={test_metrics_prod['overlap_pairs_both_hit']} | neg_FP={test_metrics_prod['negative_scenes_fp']}/{test_metrics_prod['negative_scenes_count']}",
        flush=True,
    )

    report = {
        "base_model": model_id,
        "license": "Apache-2.0",
        "trained_device": f"{runtime.backend}:{runtime.device_name}",
        "num_classes": len(VIENNA_CATEGORIES),
        "history": history,
        "best_val_f1": round(best_f1, 4),
        "cross_family_test": test_metrics,
        "cross_family_test_thr070": test_metrics_prod,
    }
    (args.output_dir / "vienna_detector_meta.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    clear_device_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune NMS-free DETR on Vienna trademark objects.")
    parser.add_argument("--data-dir", type=Path, default=Path(".lab/datasets/vienna_objects"))
    parser.add_argument("--output-dir", type=Path, default=Path(".lab/models/vienna-detr-v2-r50"))
    parser.add_argument("--hf-cache", type=Path, default=Path(".lab/hf-cache"))
    parser.add_argument("--report-out", type=Path, default=Path("docs/vienna-detector-benchmark.json"))
    parser.add_argument("--base-model", default=DEFAULT_DETECTOR_HF)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    train_detector(args)


if __name__ == "__main__":
    main()
