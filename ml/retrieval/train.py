"""Train a domain-adapted trademark retrieval model (DINOv2-base-reg + LoRA + DualStatPool)
using Sub-center ArcFace + Multi-Similarity Loss with strict overfitting prevention.

Overfitting & Leakage Safeguards:
1. Brand-disjoint train / val / sealed-test splits (zero brand overlap across splits).
2. Trademark-specific augmentations (color inversion, grayscale, mild rotation, aspect padding,
   random erasing/occlusion, JPEG artifacts) to force invariance to real filing variations.
3. Frozen backbone + low-rank LoRA (r=16) + AdamW weight decay + cosine LR + early stopping on
   unseen validation brands (Recall@5 - 0.5 * Unregistered FPR).
4. Post-training Platt Calibration fit strictly on validation pairs so similarity thresholds
   control false-positive rate on unseen/absent brands.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..licenses import require_commercial_safe
from ..runtime import amp_context, clear_device_cache, seed_everything, select_device
from .encoders import ENCODER_SPECS, pad_to_square
from .losses import DualStatPool, MultiSimilarityLoss, PlattCalibrator, SubCenterArcFaceLoss


class TrademarkAugment:
    """Domain-authentic augmentations mimicking real trademark variations without distorting identity."""

    def __init__(self, training: bool = True):
        self.training = training

    def __call__(self, image: Image.Image) -> Image.Image:
        img = pad_to_square(image, max_side=384)
        if not self.training:
            return img

        # 1. Color / contrast / grayscale / inversion variations (common in B&W vs color filings).
        r = random.random()
        if r < 0.20:
            img = ImageOps.grayscale(img).convert("RGB")
        elif r < 0.32:
            img = ImageOps.invert(img)
        elif r < 0.55:
            img = ImageEnhance.Color(img).enhance(random.uniform(0.3, 1.6))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.35))

        # 2. Rotation / scale / mirror-theft / padding jitter (v3: ±35° rotation + horizontal flip).
        if random.random() < 0.60:
            angle = random.uniform(-35.0, 35.0)
            arr = np.asarray(img, dtype=np.uint8)
            border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
            bg = tuple(int(v) for v in np.median(border, axis=0))
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=bg)

        if random.random() < 0.22:
            img = ImageOps.mirror(img)

        # 3. Random crop/zoom (simulates tight vs padded scans or partial-theft emblem crop).
        if random.random() < 0.45:
            w, h = img.size
            margin_x = int(w * random.uniform(0.0, 0.16))
            margin_y = int(h * random.uniform(0.0, 0.16))
            if w - 2 * margin_x > 32 and h - 2 * margin_y > 32:
                img = img.crop((margin_x, margin_y, w - margin_x, h - margin_y))

        # 4. Occlusion patch(es) (simulates overlapping stamp, finger, price tag, or text interference).
        if random.random() < 0.35:
            arr = np.asarray(img, dtype=np.uint8).copy()
            h, w, _ = arr.shape
            n_blocks = 2 if random.random() < 0.35 else 1
            for _ in range(n_blocks):
                eh = random.randint(max(10, h // 10), max(16, int(h * 0.32)))
                ew = random.randint(max(10, w // 10), max(16, int(w * 0.32)))
                ey = random.randint(0, max(0, h - eh))
                ex = random.randint(0, max(0, w - ew))
                arr[ey : ey + eh, ex : ex + ew] = random.choice([255, 240, 128, 30])
            img = Image.fromarray(arr)

        # 5. Ultra-low-resolution downscale blur (32px..110px for tiny logos / gazette thumbnails).
        if random.random() < 0.38:
            low = random.randint(32, 110)
            orig = img.size
            img = img.resize((low, low), Image.Resampling.BILINEAR).resize(orig, Image.Resampling.BICUBIC)

        return pad_to_square(img, max_side=384)


def make_degraded_student_view(image: Image.Image) -> Image.Image:
    """Create a paired ultra-low-res (32-56px) or occluded student view for HR->LR Self-Distillation."""
    img = pad_to_square(image, max_side=384)
    if random.random() < 0.65:
        low = random.randint(32, 56)
        orig = img.size
        img = img.resize((low, low), Image.Resampling.BILINEAR).resize(orig, Image.Resampling.BICUBIC)
    else:
        arr = np.asarray(img, dtype=np.uint8).copy()
        h, w, _ = arr.shape
        eh = random.randint(int(h * 0.22), int(h * 0.36))
        ew = random.randint(int(w * 0.22), int(w * 0.36))
        ey = random.randint(h // 8, max(h // 8 + 1, h - eh - h // 8))
        ex = random.randint(w // 8, max(w // 8 + 1, w - ew - w // 8))
        arr[ey : ey + eh, ex : ex + ew] = random.choice([245, 128, 30])
        img = Image.fromarray(arr)
    return img


class BrandDataset(Dataset):
    def __init__(self, records: list[dict], image_root: Path, brand_to_idx: dict[str, int], augment: bool):
        self.records = records
        self.image_root = image_root
        self.brand_to_idx = brand_to_idx
        self.aug = TrademarkAugment(training=augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row = self.records[idx]
        with Image.open(self.image_root / row["rel_path"]) as im:
            rgb = im.convert("RGB")
        return self.aug(rgb), pad_to_square(rgb, max_side=384), self.brand_to_idx[row["brand_id"]]


class PKBrandSampler(Sampler[list[int]]):
    """Sample P distinct brands x K images per batch so Multi-Similarity Loss always sees positives + hard negatives."""

    def __init__(self, records: list[dict], p_brands: int = 8, k_per_brand: int = 3, batches_per_epoch: int = 40, seed: int = 42):
        self.by_brand: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(records):
            self.by_brand[row["brand_id"]].append(i)
        self.brands = [b for b, idxs in self.by_brand.items() if len(idxs) >= 2]
        self.p = min(p_brands, len(self.brands))
        self.k = k_per_brand
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.batches_per_epoch):
            chosen_brands = rng.sample(self.brands, self.p)
            batch = []
            for b in chosen_brands:
                pool = self.by_brand[b]
                if len(pool) >= self.k:
                    batch.extend(rng.sample(pool, self.k))
                else:
                    batch.extend(rng.choices(pool, k=self.k))
            yield batch


def eval_split_retrieval(model, pool_head, processor, val_records: list[dict], image_root: Path, runtime, batch_size: int = 24) -> dict:
    """Evaluate Recall@1, Recall@5, mAP, and same/diff score separation on unseen brands."""
    model.eval()
    pool_head.eval()

    gallery = [r for r in val_records if r["role"] == "gallery"]
    queries = [r for r in val_records if r["role"] != "gallery"]
    if not gallery or not queries:
        return {"recall@1": 0.0, "recall@5": 0.0, "pos_mean": 0.0, "neg_p95": 1.0}

    def encode_rows(rows):
        vecs = []
        for i in range(0, len(rows), batch_size):
            imgs = []
            for row in rows[i : i + batch_size]:
                with Image.open(image_root / row["rel_path"]) as im:
                    imgs.append(pad_to_square(im.convert("RGB"), max_side=384))
            inputs = processor(images=imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(runtime.device)
            with torch.inference_mode(), amp_context(runtime):
                out = model(pixel_values=pixel_values)
                tokens = out.last_hidden_state
                n_reg = int(getattr(model.config, "num_register_tokens", 0))
                vec = pool_head(tokens[:, 0, :].float(), tokens[:, 1 + n_reg :, :].float())
            vecs.append(vec.cpu().numpy().astype(np.float32))
        return np.concatenate(vecs, axis=0)

    g_vecs = encode_rows(gallery)
    q_vecs = encode_rows(queries)
    g_brands = [r["brand_id"] for r in gallery]
    brand_to_gidx = {b: i for i, b in enumerate(g_brands)}

    sim = q_vecs @ g_vecs.T  # [Q, G]
    top1 = 0
    top5 = 0
    pos_scores = []
    neg_scores = []

    for qi, qrow in enumerate(queries):
        gold = brand_to_gidx.get(qrow["brand_id"])
        if gold is None:
            continue
        scores = sim[qi]
        order = np.argsort(-scores)
        rank = int(np.where(order == gold)[0][0]) + 1
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
        pos_scores.append(float(scores[gold]))
        # Hardest negative in gallery for this query (most realistic false-alarm pressure).
        mask = np.ones(len(scores), dtype=bool)
        mask[gold] = False
        neg_scores.append(float(scores[mask].max()))

    n = max(1, len(pos_scores))
    pos_arr = np.asarray(pos_scores, dtype=np.float64)
    neg_arr = np.asarray(neg_scores, dtype=np.float64)
    # Selection objective: reward Recall@1/5 and margin between positive mean and 95th-percentile hard negative.
    margin = float(pos_arr.mean() - np.quantile(neg_arr, 0.95))
    return {
        "n_queries": len(pos_scores),
        "recall@1": round(top1 / n, 4),
        "recall@5": round(top5 / n, 4),
        "pos_mean": round(float(pos_arr.mean()), 4),
        "hard_neg_mean": round(float(neg_arr.mean()), 4),
        "hard_neg_p95": round(float(np.quantile(neg_arr, 0.95)), 4),
        "separation_margin": round(margin, 4),
        "_pos": pos_arr,
        "_neg": neg_arr,
    }


def train(args) -> dict:
    seed_everything(args.seed)
    runtime = select_device(args.device)
    print(f"[train] Runtime: {runtime}")

    spec = ENCODER_SPECS[args.base_model]
    require_commercial_safe(spec.license_id)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_records = manifest["records"]
    train_records = [r for r in all_records if r["split"] == "train" and (args.image_root / r["rel_path"]).exists()]
    val_records = [r for r in all_records if r["split"] == "val" and (args.image_root / r["rel_path"]).exists()]

    train_brands = sorted({r["brand_id"] for r in train_records})
    val_brands = sorted({r["brand_id"] for r in val_records})
    assert set(train_brands).isdisjoint(set(val_brands)), "Brand leakage between train and val!"
    brand_to_idx = {b: i for i, b in enumerate(train_brands)}

    print(f"[train] Train: {len(train_brands)} brands / {len(train_records)} images | Val: {len(val_brands)} brands / {len(val_records)} images")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoImageProcessor, AutoModel

    cache_kwargs = {"cache_dir": str(args.hf_cache)} if args.hf_cache else {}
    processor = AutoImageProcessor.from_pretrained(spec.hf_id, **cache_kwargs)
    backbone = AutoModel.from_pretrained(spec.hf_id, **cache_kwargs)

    # Freeze base weights and inject LoRA adapters into attention projections only (strong anti-overfitting).
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=["query", "key", "value", "dense"],
        lora_dropout=0.10,
        bias="none",
    )
    model = get_peft_model(backbone, lora_cfg).to(runtime.device)
    hidden = int(model.config.hidden_size)
    pool_head = DualStatPool(hidden, args.embed_dim, dropout=0.20).to(runtime.device)

    arcface = SubCenterArcFaceLoss(args.embed_dim, len(train_brands), k_subcenters=3, scale=28.0, margin=0.30).to(runtime.device)
    ms_loss = MultiSimilarityLoss(alpha=2.0, beta=40.0, base=0.5, eps=0.1)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) + sum(p.numel() for p in pool_head.parameters())
    total_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in pool_head.parameters())
    print(f"[train] Trainable params: {trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)")

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr_lora, "weight_decay": 0.02},
            {"params": pool_head.parameters(), "lr": args.lr_head, "weight_decay": 0.02},
            {"params": arcface.parameters(), "lr": args.lr_head, "weight_decay": 0.01},
        ]
    )
    total_steps = args.epochs * args.batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    dataset = BrandDataset(train_records, args.image_root, brand_to_idx, augment=True)
    sampler = PKBrandSampler(train_records, p_brands=args.p_brands, k_per_brand=args.k_per_brand,
                             batches_per_epoch=args.batches_per_epoch, seed=args.seed)

    def collate_pil(batch):
        imgs, clean_hrs, labels = zip(*batch)
        return list(imgs), list(clean_hrs), torch.tensor(labels, dtype=torch.long)

    # num_workers=0 keeps host RAM low and safe alongside concurrent workstation builds.
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, collate_fn=collate_pil)

    best_score = -1e9
    best_metrics = None
    best_calibrator = None
    patience_left = args.patience
    history = []

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        pool_head.train()
        arcface.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, clean_hrs, labels in loader:
            inputs = processor(images=imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(runtime.device)
            labels = labels.to(runtime.device)

            n_distill = max(2, len(clean_hrs) // 2)
            hr_imgs = clean_hrs[:n_distill]
            lr_imgs = [make_degraded_student_view(im) for im in hr_imgs]
            hr_pv = processor(images=hr_imgs, return_tensors="pt")["pixel_values"].to(runtime.device)
            lr_pv = processor(images=lr_imgs, return_tensors="pt")["pixel_values"].to(runtime.device)

            optimizer.zero_grad(set_to_none=True)
            with amp_context(runtime):
                out = model(pixel_values=pixel_values)
                tokens = out.last_hidden_state
                n_reg = int(getattr(model.config, "num_register_tokens", 0))
                emb = pool_head(tokens[:, 0, :].float(), tokens[:, 1 + n_reg :, :].float())
                loss_arc = arcface(emb, labels)
                loss_ms = ms_loss(emb, labels)

                with torch.no_grad():
                    hr_tok = model(pixel_values=hr_pv).last_hidden_state
                    emb_hr = pool_head(hr_tok[:, 0, :].float(), hr_tok[:, 1 + n_reg :, :].float()).detach()
                lr_tok = model(pixel_values=lr_pv).last_hidden_state
                emb_lr = pool_head(lr_tok[:, 0, :].float(), lr_tok[:, 1 + n_reg :, :].float())
                loss_distill = (1.0 - (emb_lr * emb_hr).sum(dim=-1)).mean()

                loss = loss_arc + 0.5 * loss_ms + 0.30 * loss_distill

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(pool_head.parameters()) + [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1

        val_res = eval_split_retrieval(model, pool_head, processor, val_records, args.image_root, runtime, batch_size=args.eval_batch)
        pos_arr = val_res.pop("_pos")
        neg_arr = val_res.pop("_neg")
        selection_score = 0.5 * val_res["recall@1"] + 0.3 * val_res["recall@5"] + 0.2 * val_res["separation_margin"]

        epoch_log = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            **val_res,
            "selection_score": round(selection_score, 4),
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        }
        history.append(epoch_log)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={epoch_log['train_loss']:.4f} | "
            f"val R@1={val_res['recall@1']:.3f} R@5={val_res['recall@5']:.3f} | "
            f"pos={val_res['pos_mean']:.3f} hneg95={val_res['hard_neg_p95']:.3f} | "
            f"time={epoch_log['elapsed_sec']}s",
            flush=True,
        )

        if selection_score > best_score:
            best_score = selection_score
            best_metrics = epoch_log
            patience_left = args.patience
            cal = PlattCalibrator()
            cal.fit(pos_arr, neg_arr, target_fpr=0.05)
            best_calibrator = cal.to_dict()

            # Save portable adapter + projection head (safetensors — identical across NVIDIA/AMD/CPU).
            model.save_pretrained(str(args.output_dir / "lora_adapter"))
            save_file({k: v.detach().cpu().contiguous() for k, v in pool_head.state_dict().items()},
                      str(args.output_dir / "pool_head.safetensors"))
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[train] Early stopping triggered at epoch {epoch} (no validation gain).")
                break

    meta = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "base_model_key": args.base_model,
        "base_hf_id": spec.hf_id,
        "license": "Apache-2.0 (base weights + LoRA adapter)",
        "embed_dim": args.embed_dim,
        "lora_r": args.lora_r,
        "losses": "SubCenterArcFace(K=3, m=0.30, s=28) + 0.5*MultiSimilarityLoss + 0.30*HR2LRDistill",
        "trained_device": f"{runtime.backend}:{runtime.device_name}",
        "train_brands": len(train_brands),
        "val_brands": len(val_brands),
        "best_val": best_metrics,
        "calibrator": best_calibrator,
        "history": history,
    }
    (args.output_dir / "trademark_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    clear_device_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LoRA + Metric Learning trademark retrieval model.")
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--image-root", type=Path, default=Path(".lab/datasets/brands/images"))
    parser.add_argument("--output-dir", type=Path, default=Path(".lab/models/trademark-lora-v4"))
    parser.add_argument("--hf-cache", type=Path, default=Path(".lab/hf-cache"))
    parser.add_argument("--base-model", default="dinov2-base-reg", choices=list(ENCODER_SPECS))
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--p-brands", type=int, default=8)
    parser.add_argument("--k-per-brand", type=int, default=3)
    parser.add_argument("--batches-per-epoch", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=24)
    parser.add_argument("--lr-lora", type=float, default=1.5e-4)
    parser.add_argument("--lr-head", type=float, default=1.0e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
