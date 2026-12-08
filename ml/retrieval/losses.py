"""Metric learning losses, GeM pooling, and score calibration for trademark retrieval."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMPooling(nn.Module):
    """Generalized Mean Pooling over ViT spatial patch tokens."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # patch_tokens: [B, N, D]
        p = self.p.clamp(min=1.0, max=6.0)
        # Shift to non-negative softplus-like magnitude or signed power pooling; clamp for numerical stability.
        x = patch_tokens.clamp(min=self.eps)
        return x.pow(p).mean(dim=1).pow(1.0 / p)


class DualStatPool(nn.Module):
    """Combine CLS token + spatial patch mean/max statistics into a normalized retrieval vector."""

    def __init__(self, in_dim: int, out_dim: int = 512, dropout: float = 0.15, *, single_item_batchnorm: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.single_item_batchnorm = single_item_batchnorm
        self.norm = nn.LayerNorm(in_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim * 2, out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, cls_token: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        # Combine global CLS with L2-weighted spatial average (robust to layout shifts and background padding).
        patch_norms = patch_tokens.norm(dim=-1, keepdim=True)
        weights = F.softmax(patch_norms / math.sqrt(self.in_dim), dim=1)
        patch_pool = (patch_tokens * weights).sum(dim=1)
        fused = torch.cat([cls_token, patch_pool], dim=-1)
        x = self.proj(self.drop(self.norm(fused)))
        if x.shape[0] > 1 or (self.single_item_batchnorm and not self.training):
            x = self.bn(x)
        return F.normalize(x, p=2, dim=-1)


class SubCenterArcFaceLoss(nn.Module):
    """Sub-center ArcFace (Deng et al., ECCV 2020): K sub-centers per brand handle multi-layout logos."""

    def __init__(self, embed_dim: int, num_classes: int, k_subcenters: int = 3, scale: float = 28.0, margin: float = 0.30):
        super().__init__()
        self.num_classes = num_classes
        self.k_subcenters = k_subcenters
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes * k_subcenters, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        # [B, C * K] -> [B, C, K] -> max over K sub-centers
        cosine_all = F.linear(embeddings, w).view(-1, self.num_classes, self.k_subcenters)
        cosine = cosine_all.max(dim=-1).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return F.cross_entropy(logits, labels, label_smoothing=0.05)


class MultiSimilarityLoss(nn.Module):
    """Multi-Similarity Loss (Wang et al., CVPR 2019) with online hard positive/negative mining."""

    def __init__(self, alpha: float = 2.0, beta: float = 40.0, base: float = 0.5, eps: float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.base = base
        self.eps = eps

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = torch.matmul(embeddings, embeddings.t())
        batch_size = embeddings.size(0)
        eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
        neg_mask = (labels.unsqueeze(0) != labels.unsqueeze(1))

        losses = []
        for i in range(batch_size):
            pos_sims = sim[i][pos_mask[i]]
            neg_sims = sim[i][neg_mask[i]]
            if pos_sims.numel() == 0 or neg_sims.numel() == 0:
                continue
            hard_neg = neg_sims[neg_sims + self.eps > pos_sims.min()]
            hard_pos = pos_sims[pos_sims - self.eps < neg_sims.max()]
            if hard_neg.numel() == 0 or hard_pos.numel() == 0:
                continue
            pos_term = (1.0 / self.alpha) * torch.log1p(torch.exp(-self.alpha * (hard_pos - self.base)).sum())
            neg_term = (1.0 / self.beta) * torch.log1p(torch.exp(self.beta * (hard_neg - self.base)).sum())
            losses.append(pos_term + neg_term)

        if not losses:
            return embeddings.sum() * 0.0
        return torch.stack(losses).mean()


class PlattCalibrator:
    """Calibrate raw cosine similarities into well-calibrated match probabilities & FPR thresholds."""

    def __init__(self, coef: float = 10.0, intercept: float = -7.0, threshold_fpr05: float = 0.75):
        self.coef = float(coef)
        self.intercept = float(intercept)
        self.threshold_fpr05 = float(threshold_fpr05)

    def fit(self, positive_scores: np.ndarray, negative_scores: np.ndarray, target_fpr: float = 0.05) -> dict:
        from sklearn.linear_model import LogisticRegression

        x = np.concatenate([positive_scores, negative_scores]).reshape(-1, 1)
        y = np.concatenate([np.ones(len(positive_scores)), np.zeros(len(negative_scores))])
        clf = LogisticRegression(C=100.0, class_weight="balanced", max_iter=500)
        clf.fit(x, y)
        self.coef = float(clf.coef_[0, 0])
        self.intercept = float(clf.intercept_[0])
        self.threshold_fpr05 = float(np.quantile(negative_scores, 1.0 - target_fpr))
        return self.to_dict()

    def predict_proba(self, scores: np.ndarray | float) -> np.ndarray | float:
        logits = self.coef * np.asarray(scores, dtype=np.float64) + self.intercept
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return float(probs) if np.isscalar(scores) else probs

    def to_dict(self) -> dict:
        return {
            "coef": round(self.coef, 6),
            "intercept": round(self.intercept, 6),
            "threshold_fpr05": round(self.threshold_fpr05, 6),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlattCalibrator":
        return cls(data["coef"], data["intercept"], data["threshold_fpr05"])
