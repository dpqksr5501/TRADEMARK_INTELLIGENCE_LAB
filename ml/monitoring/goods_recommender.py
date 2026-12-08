"""NCL 13-2026 Nice Classification Goods & Services Recommender + Trademark Distinctiveness Pre-Check.

1. NiceGoodsRecommender:
   - Loads dynamic external taxonomy (`data/ncl_13_2026_taxonomy.json`, NCL 13-2026) so future WIPO/KIPO
     revisions require zero code changes.
   - Reuses the already-cached `intfloat/multilingual-e5-small` (MIT, 0 MB extra storage) fused with
     lexical keyword boosting to recommend Top-K Nice classes and KIPO similar group codes.
2. check_distinctiveness:
   - Screens self-filing marks for Article 33(1)(1)-(3) Korean Trademark Act refusal risks
     (generic product names, purely descriptive / laudatory / geographic terms).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np

from ml.retrieval.names import extract_dominant_part, latin_fold, normalize_name
from .scorer import MultilingualTextEncoder


# Purely descriptive, laudatory, geographic, or generic terms (상표법 제33조 제1항 성질표시·보통명칭 위험).
_DESCRIPTIVE_TERMS = frozenset({
    # Korean descriptive / laudatory / generic
    "맛있는", "신선한", "빠른", "최고", "최고급", "프리미엄", "진짜", "원조", "명품", "착한", "건강한",
    "수제", "천연", "유기농", "국산", "국내산", "전통", "특급", "스페셜", "베스트", "굿", "슈퍼",
    "김치", "커피", "카페", "빵", "베이커리", "치킨", "피자", "라면", "음식", "간식", "사료",
    "배송", "택배", "쇼핑", "쇼핑몰", "마켓", "스토어", "화장품", "의류", "패션", "신발", "가방",
    "뷰티", "서비스", "솔루션", "시스템", "플랫폼", "테크", "디지털", "온라인", "모바일",
    "서울", "부산", "제주", "한국", "코리아", "대한민국", "강남", "용인", "경기",
    "주식회사", "유한회사", "컴퍼니", "그룹", "연구소", "스튜디오", "랩", "센터", "클리닉", "병원",
    # English descriptive / laudatory / generic
    "best", "good", "super", "ultra", "premium", "fresh", "fast", "quick", "smart", "natural",
    "organic", "original", "real", "pure", "clean", "healthy", "quality", "special", "top", "pro",
    "korea", "korean", "seoul", "global", "world", "international", "national",
    "coffee", "cafe", "bakery", "food", "kitchen", "mart", "market", "shop", "store", "mall",
    "fashion", "beauty", "cosmetics", "tech", "soft", "software", "solution", "system", "studio",
    "lab", "labs", "group", "company", "co", "ltd", "inc", "corp", "official", "brand", "service",
})


@dataclass
class DistinctivenessReport:
    mark_name: str
    dominant_part: str
    status: str  # "HIGH_REFUSAL_RISK" | "WEAK_DISTINCTIVENESS" | "DISTINCTIVE"
    distinctive_ratio: float
    flagged_descriptive_tokens: list[str] = field(default_factory=list)
    distinctive_tokens: list[str] = field(default_factory=list)
    advice_ko: str = ""


def check_distinctiveness(mark_name: str) -> DistinctivenessReport:
    """Screen a candidate trademark name for Article 33 descriptive/generic refusal risks before filing."""
    norm = normalize_name(mark_name)
    tokens = re.findall(r"[a-z0-9가-힣]+", latin_fold(norm))
    if not tokens:
        return DistinctivenessReport(
            mark_name=mark_name,
            dominant_part="",
            status="HIGH_REFUSAL_RISK",
            distinctive_ratio=0.0,
            advice_ko="유효한 문자 표장이 감지되지 않았습니다.",
        )

    flagged = [t for t in tokens if t in _DESCRIPTIVE_TERMS or t.isdigit()]
    distinctive = [t for t in tokens if t not in _DESCRIPTIVE_TERMS and not t.isdigit()]
    ratio = len(distinctive) / len(tokens)
    dom = extract_dominant_part(mark_name)

    if len(distinctive) == 0:
        return DistinctivenessReport(
            mark_name=mark_name,
            dominant_part=dom,
            status="HIGH_REFUSAL_RISK",
            distinctive_ratio=0.0,
            flagged_descriptive_tokens=flagged,
            distinctive_tokens=[],
            advice_ko=(
                f"거절 위험 높음(상표법 제33조 성질표시·보통명칭): 모든 구성 단어({', '.join(flagged)})가 "
                "일반 명칭·지역명·성질 표시어에 해당합니다. 독창적인 조어(예: 고유 브랜드명)를 결합하세요."
            ),
        )
    if ratio < 0.50 or (len(distinctive) == 1 and len(distinctive[0]) <= 2 and len(flagged) >= 1):
        return DistinctivenessReport(
            mark_name=mark_name,
            dominant_part=dom,
            status="WEAK_DISTINCTIVENESS",
            distinctive_ratio=round(ratio, 3),
            flagged_descriptive_tokens=flagged,
            distinctive_tokens=distinctive,
            advice_ko=(
                f"식별력 주의: 식별력 없는 단어({', '.join(flagged)}) 비중이 높습니다. "
                f"실질 요부 '{' '.join(distinctive)}' 중심으로 선행 상표 충돌을 정밀 검토하세요."
            ),
        )
    return DistinctivenessReport(
        mark_name=mark_name,
        dominant_part=dom,
        status="DISTINCTIVE",
        distinctive_ratio=round(ratio, 3),
        flagged_descriptive_tokens=flagged,
        distinctive_tokens=distinctive,
        advice_ko=f"기본 식별력 양호(핵심 요부: '{' '.join(distinctive)}'). 동일·유사군 선행 상표 검색을 진행하세요.",
    )


class NiceGoodsRecommender:
    """Hybrid Dense (multilingual-e5-small, MIT) + Lexical Nice Classification (NCL 13-2026) recommender."""

    def __init__(
        self,
        taxonomy_path: Path = Path("data/ncl_13_2026_taxonomy.json"),
        *,
        text_encoder: MultilingualTextEncoder | None = None,
        cache_dir: Path | None = None,
        device: str = "auto",
    ):
        payload = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        self.edition: str = payload["edition"]
        self.classes: list[dict] = payload["classes"]
        self._encoder = text_encoder
        self._cache_dir = cache_dir
        self._device = device
        self._class_vecs: np.ndarray | None = None

    def _ensure_index(self) -> None:
        if self._class_vecs is not None:
            return
        if self._encoder is None:
            self._encoder = MultilingualTextEncoder("e5-small", cache_dir=self._cache_dir, device=self._device)
        passages = [
            f"{c['title_ko']} | {c['title_en']} | {', '.join(c['keywords'])}"
            for c in self.classes
        ]
        self._class_vecs = self._encoder.encode(passages, is_query=False)

    def recommend(self, business_description: str, *, top_k: int = 3) -> list[dict]:
        """Recommend Top-K NCL 13-2026 Nice classes & similar group codes from Korean/English text."""
        self._ensure_index()
        assert self._encoder is not None and self._class_vecs is not None
        q_vec = self._encoder.encode([business_description], is_query=True)[0]
        dense_scores = self._class_vecs @ q_vec

        norm_desc = normalize_name(business_description)
        results = []
        for idx, cls in enumerate(self.classes):
            matched_kw = [kw for kw in cls["keywords"] if normalize_name(kw) in norm_desc]
            lex_boost = min(0.28, 0.14 * len(matched_kw))
            # Rescale E5 cosine (~0.72..0.92) into readable 0..1 confidence plus lexical hit bonus.
            dense_norm = max(0.0, min(1.0, (float(dense_scores[idx]) - 0.72) / 0.22))
            final_score = round(min(1.0, 0.72 * dense_norm + lex_boost), 4)
            results.append({
                "nice_class": cls["nice_class"],
                "edition": self.edition,
                "title_ko": cls["title_ko"],
                "similar_groups": cls["similar_groups"],
                "score": final_score,
                "dense_cos": round(float(dense_scores[idx]), 4),
                "matched_keywords": matched_kw,
            })
        results.sort(key=lambda r: -r["score"])
        return results[:top_k]
