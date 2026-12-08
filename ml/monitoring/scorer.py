"""Production trademark monitoring scorer:
1. Multilingual wordmark conceptual similarity (intfloat/multilingual-e5-small or BAAI/bge-m3, MIT).
2. Similar Group Code (유사군 코드) & cross-class Nice overlap.
3. Applicant / affiliate whitelist suppression & opposition D-Day urgency.
4. 4-axis breakdown (Visual / Phonetic / Conceptual / Vienna) + Reciprocal Rank Fusion (RRF) + Risk Tier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ml.retrieval.names import extract_dominant_part, latin_fold, match_name, normalize_name
from ..licenses import require_commercial_safe
from ..runtime import amp_context, select_device


TEXT_ENCODER_SPECS: dict[str, dict] = {
    "e5-small": {
        "hf_id": "intfloat/multilingual-e5-small",
        "embed_dim": 384,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    "bge-m3": {
        "hf_id": "BAAI/bge-m3",
        "embed_dim": 1024,
        "query_prefix": "",
        "passage_prefix": "",
    },
}

# Cross-class similar group clusters (KIPO/WIPO practice: different Nice classes that still conflict).
CROSS_CLASS_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset({"G0901", "S4201", "S4202"}),  # Software / AI (Cl.9) <-> SaaS / Cloud (Cl.42)
    frozenset({"G3001", "G3002", "S4301"}),  # Coffee / Tea / Bakery (Cl.30) <-> Cafe / F&B (Cl.43)
    frozenset({"G2501", "G1801", "G1401"}),  # Apparel (Cl.25) <-> Bags (Cl.18) <-> Jewelry (Cl.14)
    frozenset({"G0301", "G0501"}),           # Cosmetics (Cl.3) <-> Pharmaceuticals (Cl.5)
    frozenset({"S3501", "S4201", "S3601"}),  # Retail/Platform (Cl.35) <-> SaaS (Cl.42) <-> Fintech (Cl.36)
)

CROSS_NICE_CLASS_LINKS: dict[int, frozenset[int]] = {
    9: frozenset({42, 35}),
    42: frozenset({9, 35, 36}),
    30: frozenset({43, 29}),
    43: frozenset({30, 29}),
    25: frozenset({18, 14}),
    18: frozenset({25}),
    3: frozenset({5}),
    5: frozenset({3}),
}


class MultilingualTextEncoder:
    """Device-agnostic (CUDA / ROCm / CPU) multilingual wordmark conceptual encoder."""

    def __init__(
        self,
        model_key: str = "e5-small",
        *,
        cache_dir: Path | None = None,
        device: str = "auto",
        local_files_only: bool = False,
    ):
        if model_key not in TEXT_ENCODER_SPECS:
            raise ValueError(f"Unknown text encoder key: {model_key}. Choices: {list(TEXT_ENCODER_SPECS)}")
        self.spec = TEXT_ENCODER_SPECS[model_key]
        self.model_key = model_key
        require_commercial_safe(self.spec["hf_id"])
        self.runtime = select_device(device)
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.local_files_only = local_files_only
        self.embed_dim = int(self.spec["embed_dim"])
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        kwargs = {"cache_dir": self.cache_dir} if self.cache_dir else {}
        kwargs.update(local_files_only=self.local_files_only, trust_remote_code=False)
        self._tokenizer = AutoTokenizer.from_pretrained(self.spec["hf_id"], **kwargs)
        self._model = AutoModel.from_pretrained(self.spec["hf_id"], use_safetensors=True, **kwargs).to(self.runtime.device).eval()

    def encode(self, texts: Sequence[str], *, is_query: bool = True, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        self._load()
        prefix = self.spec["query_prefix"] if is_query else self.spec["passage_prefix"]
        prefixed = [f"{prefix}{t.strip()}" for t in texts]
        outputs = []
        for start in range(0, len(prefixed), batch_size):
            chunk = prefixed[start : start + batch_size]
            batch = self._tokenizer(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
            batch = {k: v.to(self.runtime.device) for k, v in batch.items()}
            with torch.inference_mode(), amp_context(self.runtime):
                out = self._model(**batch)
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                normed = F.normalize(pooled, p=2, dim=-1)
            outputs.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)


def similar_group_overlap(
    watched_classes: Sequence[int],
    watched_groups: Sequence[str],
    cand_classes: Sequence[int],
    cand_groups: Sequence[str],
) -> tuple[float, str]:
    """Return (goods_factor 0..1, reason) reflecting KIPO/WIPO similar-group & cross-class conflict rules."""
    wg = {g.strip().upper() for g in watched_groups if g and g.strip()}
    cg = {g.strip().upper() for g in cand_groups if g and g.strip()}
    if wg and cg:
        if wg & cg:
            return 1.0, f"유사군 일치 ({', '.join(sorted(wg & cg))})"
        for cluster in CROSS_CLASS_CLUSTERS:
            if (wg & cluster) and (cg & cluster):
                return 0.85, "이종 류 교차 유사군 충돌"

    wc = set(int(c) for c in watched_classes)
    cc = set(int(c) for c in cand_classes)
    if wc and cc:
        if wc & cc:
            return 0.70, f"동일 니스 류 ({sorted(wc & cc)})"
        for c in wc:
            if cc & CROSS_NICE_CLASS_LINKS.get(c, frozenset()):
                return 0.55, f"연관 니스 류 ({sorted(wc)} ↔ {sorted(cc)})"
        return 0.15, "비유사 지정상품 류"
    return 0.60, "상품류 미지정(보수적 중간 가중치)"


def opposition_urgency(
    publication_date: date | str | None,
    *,
    as_of: date | None = None,
    window_days: int = 60,
) -> dict:
    """Compute opposition deadline D-Day and urgency tier from gazette publication date."""
    if not publication_date:
        return {"days_remaining": None, "urgency": "UNKNOWN", "deadline": None}
    pub = date.fromisoformat(publication_date) if isinstance(publication_date, str) else publication_date
    today = as_of or date.today()
    deadline = pub + timedelta(days=window_days)
    remaining = (deadline - today).days
    if remaining < 0:
        tier = "EXPIRED"
    elif remaining <= 14:
        tier = "CRITICAL"
    elif remaining <= 30:
        tier = "HIGH"
    else:
        tier = "NORMAL"
    return {"days_remaining": remaining, "urgency": tier, "deadline": deadline.isoformat()}


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion across Visual, Phonetic, and Conceptual candidate lists."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank_idx, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class TrademarkProfile:
    code: str
    name: str
    applicant: str = ""
    aliases: tuple[str, ...] = ()
    nice_classes: tuple[int, ...] = ()
    similar_groups: tuple[str, ...] = ()
    vienna_codes: tuple[str, ...] = ()
    publication_date: str | None = None
    extra_concepts: tuple[str, ...] = ()


@dataclass
class MonitorAssessment:
    watched_code: str
    candidate_code: str
    risk_tier: str  # "HIGH" | "MEDIUM" | "LOW" | "SUPPRESSED"
    combined_score: float
    visual_score: float
    phonetic_score: float
    phonetic_kind: str
    conceptual_score: float
    vienna_overlap: float
    goods_factor: float
    goods_reason: str
    urgency: dict
    suppressed_reason: str | None = None
    reasons_ko: list[str] = field(default_factory=list)


class TrademarkMonitorScorer:
    """Combine Visual, Phonetic, Conceptual, Vienna, Goods, Applicant Whitelist, and Opposition D-Day."""

    def __init__(
        self,
        *,
        applicant_whitelist: Sequence[str] = (),
        text_encoder: MultilingualTextEncoder | None = None,
    ):
        self.whitelist = {extract_dominant_part(a) for a in applicant_whitelist if a and a.strip()}
        self.text_encoder = text_encoder

    def _is_whitelisted(self, applicant: str) -> bool:
        if not applicant or not self.whitelist:
            return False
        dom = extract_dominant_part(applicant)
        return dom in self.whitelist or any(w in dom or dom in w for w in self.whitelist if len(w) >= 3)

    def score_pair(
        self,
        watched: TrademarkProfile,
        candidate: TrademarkProfile,
        *,
        visual_score: float = 0.0,
        conceptual_score: float | None = None,
        as_of: date | None = None,
    ) -> MonitorAssessment:
        urg = opposition_urgency(candidate.publication_date, as_of=as_of)

        # 1. Self / Affiliate suppression check
        if self._is_whitelisted(candidate.applicant):
            return MonitorAssessment(
                watched_code=watched.code,
                candidate_code=candidate.code,
                risk_tier="SUPPRESSED",
                combined_score=0.0,
                visual_score=round(visual_score, 4),
                phonetic_score=0.0,
                phonetic_kind="suppressed",
                conceptual_score=0.0,
                vienna_overlap=0.0,
                goods_factor=0.0,
                goods_reason="자사·계열사 화이트리스트 제외",
                urgency=urg,
                suppressed_reason=f"self_affiliate_whitelisted:{candidate.applicant}",
                reasons_ko=[f"출원인({candidate.applicant})이 자사/계열사 화이트리스트에 포함되어 경보를 제외했습니다."],
            )

        # 2. Phonetic / Dominant-part / Name matching
        q_norm = normalize_name(watched.name)
        match = match_name(q_norm, latin_fold(q_norm), candidate.name, candidate.aliases)
        phonetic_kind = match[0] if match else "none"
        phonetic_score = float(match[1]) if match else 0.0

        # 3. Conceptual text similarity (optional MultilingualTextEncoder)
        if conceptual_score is None:
            if self.text_encoder is not None and watched.name and candidate.name:
                w_dom = extract_dominant_part(watched.name)
                c_dom = extract_dominant_part(candidate.name)
                vecs = self.text_encoder.encode([w_dom, c_dom], is_query=True)
                # E5 cosine baseline for unrelated pairs sits around ~0.72-0.78; rescale to 0..1 practical range.
                raw_cos = float(vecs[0] @ vecs[1])
                conceptual_score = max(0.0, min(1.0, (raw_cos - 0.72) / 0.25))
            else:
                conceptual_score = 0.0

        # 4. Vienna code overlap (Jaccard)
        wv, cv = set(watched.vienna_codes), set(candidate.vienna_codes)
        vienna_overlap = len(wv & cv) / len(wv | cv) if (wv and cv) else 0.0

        # 5. Goods / Similar Group overlap
        goods_factor, goods_reason = similar_group_overlap(
            watched.nice_classes, watched.similar_groups,
            candidate.nice_classes, candidate.similar_groups,
        )

        # 6. Trademark law principle: ANY single strong axis (visual OR phonetic OR conceptual) can establish conflict!
        peak_similarity = max(visual_score, phonetic_score, conceptual_score)
        avg_support = 0.45 * visual_score + 0.35 * phonetic_score + 0.15 * conceptual_score + 0.05 * vienna_overlap
        raw_mark_sim = 0.65 * peak_similarity + 0.35 * avg_support
        combined = round(raw_mark_sim * (0.35 + 0.65 * goods_factor), 4)

        if combined >= 0.72 or (peak_similarity >= 0.85 and goods_factor >= 0.70):
            tier = "HIGH"
        elif combined >= 0.48 or (peak_similarity >= 0.70 and goods_factor >= 0.55):
            tier = "MEDIUM"
        else:
            tier = "LOW"

        reasons = []
        if visual_score >= 0.68:
            reasons.append(f"외관 유사도 높음 ({visual_score:.2f})")
        if phonetic_score >= 0.78:
            reasons.append(f"호칭·요부 일치 ({phonetic_kind}, {phonetic_score:.2f})")
        if conceptual_score >= 0.65:
            reasons.append(f"다국어 관념 유사 ({conceptual_score:.2f})")
        if vienna_overlap >= 0.50:
            reasons.append(f"비엔나 도형 구성 겹침 ({vienna_overlap:.0%})")
        reasons.append(f"지정상품: {goods_reason}")
        if urg["urgency"] in ("CRITICAL", "HIGH"):
            reasons.append(f"이의신청 마감 임박 (D-{urg['days_remaining']})")

        return MonitorAssessment(
            watched_code=watched.code,
            candidate_code=candidate.code,
            risk_tier=tier,
            combined_score=combined,
            visual_score=round(visual_score, 4),
            phonetic_score=round(phonetic_score, 4),
            phonetic_kind=phonetic_kind,
            conceptual_score=round(conceptual_score, 4),
            vienna_overlap=round(vienna_overlap, 4),
            goods_factor=round(goods_factor, 4),
            goods_reason=goods_reason,
            urgency=urg,
            reasons_ko=reasons,
        )
