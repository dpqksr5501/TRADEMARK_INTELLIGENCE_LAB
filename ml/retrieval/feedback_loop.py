"""Human-in-the-Loop Active Learning: Reviewer Feedback Store + Rollback-Safe Incremental LoRA Update.

When trademark examiners or attorneys mark a search result as:
  - 'similar_conflict' (Positive: real lookalike / imitation that must score high), or
  - 'false_positive'   (Hard Negative: visually close but legally distinct mark that must be pushed apart),
this module logs the pair and runs a regularized, low-LR incremental LoRA update with an automatic
Validation Regression Guard so the model adapts to Hotwide's client portfolio without catastrophic forgetting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from ..runtime import amp_context, clear_device_cache, select_device
from .encoders import ENCODER_SPECS, pad_to_square
from .losses import DualStatPool
from .train import eval_split_retrieval


@dataclass(frozen=True)
class FeedbackRecord:
    query_path: str
    candidate_path: str
    label: str  # "similar_conflict" | "false_positive"
    reviewer: str = "attorney"
    notes: str = ""
    created_at: str = ""


class FeedbackStore:
    """Append-only JSONL store for attorney similarity judgments."""

    def __init__(self, path: Path = Path("data/reviewer_feedback.jsonl")):
        self.path = Path(path)

    def add(self, query_path: str, candidate_path: str, label: str, *, reviewer: str = "attorney", notes: str = "") -> FeedbackRecord:
        if label not in ("similar_conflict", "false_positive"):
            raise ValueError("label must be 'similar_conflict' or 'false_positive'.")
        rec = FeedbackRecord(
            query_path=str(query_path),
            candidate_path=str(candidate_path),
            label=label,
            reviewer=reviewer,
            notes=notes,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def load_all(self) -> list[FeedbackRecord]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(FeedbackRecord(**json.loads(line)))
        return rows


def incremental_lora_update(
    checkpoint_dir: Path,
    feedback_records: list[FeedbackRecord],
    *,
    output_dir: Path | None = None,
    manifest_path: Path = Path("data/brand_catalog_manifest.json"),
    image_root: Path = Path(".lab/datasets/brands/images"),
    hf_cache: Path = Path(".lab/hf-cache"),
    steps: int = 12,
    lr: float = 3e-5,
    anchor_reg: float = 0.05,
    max_val_drop: float = 0.005,
    device: str = "auto",
) -> dict:
    """Incrementally adapt LoRA + DualStatPool on reviewer pairs with weight-anchor regularization and val guard."""
    if not feedback_records:
        return {"promoted": False, "reason": "no_feedback_records"}

    runtime = select_device(device)
    meta = json.loads((checkpoint_dir / "trademark_meta.json").read_text(encoding="utf-8"))
    spec = ENCODER_SPECS[meta["base_model_key"]]
    embed_dim = int(meta["embed_dim"])

    from peft import PeftModel
    from transformers import AutoImageProcessor, AutoModel

    cache_kwargs = {"cache_dir": str(hf_cache)} if hf_cache else {}
    processor = AutoImageProcessor.from_pretrained(spec.hf_id, **cache_kwargs)
    backbone = AutoModel.from_pretrained(spec.hf_id, **cache_kwargs)
    model = PeftModel.from_pretrained(backbone, str(checkpoint_dir / "lora_adapter"), is_trainable=True).to(runtime.device)

    hidden = int(model.config.hidden_size)
    pool_head = DualStatPool(hidden, embed_dim, dropout=0.0)
    pool_head.load_state_dict(load_file(str(checkpoint_dir / "pool_head.safetensors")))
    pool_head.to(runtime.device)

    # Snapshot pre-update weights for L2 anchor regularization (prevents forgetting).
    trainable = [p for p in model.parameters() if p.requires_grad] + list(pool_head.parameters())
    anchors = [p.detach().clone() for p in trainable]

    # Measure pre-update validation baseline if manifest exists.
    val_records = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_records = [r for r in manifest["records"] if r["split"] == "val" and (image_root / r["rel_path"]).exists()]

    pre_val = eval_split_retrieval(model, pool_head, processor, val_records, image_root, runtime) if val_records else None

    # Load feedback pair images once.
    pairs = []
    for rec in feedback_records:
        qp, cp = Path(rec.query_path), Path(rec.candidate_path)
        if not (qp.exists() and cp.exists()):
            continue
        with Image.open(qp) as qi, Image.open(cp) as ci:
            pairs.append((pad_to_square(qi.convert("RGB"), 384), pad_to_square(ci.convert("RGB"), 384), rec.label))
    if not pairs:
        return {"promoted": False, "reason": "no_existing_pair_images"}

    def pair_cosines() -> list[float]:
        model.eval()
        pool_head.eval()
        scores = []
        with torch.inference_mode(), amp_context(runtime):
            for qa, ca, _ in pairs:
                inp = processor(images=[qa, ca], return_tensors="pt")["pixel_values"].to(runtime.device)
                toks = model(pixel_values=inp).last_hidden_state
                n_reg = int(getattr(model.config, "num_register_tokens", 0))
                vecs = pool_head(toks[:, 0, :].float(), toks[:, 1 + n_reg :, :].float())
                scores.append(round(float((vecs[0] * vecs[1]).sum().item()), 4))
        return scores

    before_pair_scores = pair_cosines()

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    model.train()
    pool_head.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        imgs = []
        for qa, ca, _ in pairs:
            imgs.extend([qa, ca])
        inp = processor(images=imgs, return_tensors="pt")["pixel_values"].to(runtime.device)
        with amp_context(runtime):
            toks = model(pixel_values=inp).last_hidden_state
            n_reg = int(getattr(model.config, "num_register_tokens", 0))
            vecs = pool_head(toks[:, 0, :].float(), toks[:, 1 + n_reg :, :].float())

        pair_loss = torch.tensor(0.0, device=runtime.device)
        for idx, (_, _, lbl) in enumerate(pairs):
            cos = (vecs[2 * idx] * vecs[2 * idx + 1]).sum()
            if lbl == "similar_conflict":
                # Push lookalike positive pairs above 0.80 cosine similarity.
                pair_loss = pair_loss + F.relu(0.80 - cos) ** 2
            else:
                # Push attorney-confirmed false positives below 0.42 cosine similarity.
                pair_loss = pair_loss + F.relu(cos - 0.42) ** 2
        pair_loss = pair_loss / len(pairs)

        reg_loss = sum(((p - a) ** 2).mean() for p, a in zip(trainable, anchors)) / len(trainable)
        total_loss = pair_loss + anchor_reg * reg_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=0.5)
        optimizer.step()

    after_pair_scores = pair_cosines()
    post_val = eval_split_retrieval(model, pool_head, processor, val_records, image_root, runtime) if val_records else None

    regressed = False
    if pre_val and post_val:
        regressed = post_val["recall@1"] < (pre_val["recall@1"] - max_val_drop)

    promoted = not regressed
    if promoted and output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_dir / "lora_adapter"))
        save_file({k: v.detach().cpu().contiguous() for k, v in pool_head.state_dict().items()}, str(output_dir / "pool_head.safetensors"))
        updated_meta = dict(meta)
        updated_meta["feedback_pairs_applied"] = len(pairs)
        updated_meta["feedback_updated_at"] = datetime.now(timezone.utc).isoformat()
        (output_dir / "trademark_meta.json").write_text(json.dumps(updated_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    clear_device_cache()
    return {
        "promoted": promoted,
        "regressed": regressed,
        "n_pairs": len(pairs),
        "before_pair_scores": before_pair_scores,
        "after_pair_scores": after_pair_scores,
        "pre_val_r1": pre_val["recall@1"] if pre_val else None,
        "post_val_r1": post_val["recall@1"] if post_val else None,
    }
