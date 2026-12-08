"""Benchmark Phase 1 monitoring engine: dominant-part, cross-script phonetics, multilingual conceptual E5, and risk tiers."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import time

import numpy as np

from ml.retrieval.names import extract_dominant_part, latin_fold, match_name, normalize_name
from .scorer import MultilingualTextEncoder, TrademarkMonitorScorer, TrademarkProfile


PHONETIC_POS_PAIRS = [
    ("HOTWIDE", "주식회사 핫와이드 코리아"),
    ("STARBUCKS", "스타벅스 커피"),
    ("COFFEE", "코피 스튜디오"),
    ("KAFE", "CAFE"),
    ("PHARMACY", "FARMACY"),
    ("SAMSUNG", "삼성전자"),  # wait: 삼성 vs SAMSUNG -> let's test 삼성 <-> SAMSUNG!
    ("삼성", "SAMSUNG"),
    ("신라", "실라"),
    ("Dang Quang", "Đăng Quang"),
    ("APPLE", "애플 코리아"),
    ("DOCKER", "도커 랩스"),
    ("NAVER", "네이버 주식회사"),
]

# Remove 삼성전자 (extra morpheme 전자) from strict phonetic exact list, keep pure phonetic pairs
PHONETIC_POS_PAIRS = [p for p in PHONETIC_POS_PAIRS if p[1] != "삼성전자"]

PHONETIC_NEG_PAIRS = [
    ("HOTWIDE", "COLDNARROW"),
    ("STARBUCKS", "MOONDOLLAR"),
    ("APPLE", "ORANGE"),
    ("삼성", "LG전자"),
    ("DOCKER", "KUBERNETES"),
    ("NAVER", "KAKAO"),
    ("커피", "자동차"),
    ("신라", "백제"),
]

CONCEPTUAL_QUERIES = [
    ("APPLE", ["사과", "POMME", "quả táo"], ["자동차", "구름", "방패", "시계"]),
    ("BLUE WHALE", ["푸른 고래", "cá voi xanh"], ["빨간 사과", "황금 왕관", "커피콩"]),
    ("GOLDEN CROWN", ["황금 왕관", "vương miện vàng"], ["검은 고양이", "파란 물결", "삼각형"]),
    ("GREEN LEAF", ["초록 나뭇잎", "lá xanh"], ["불꽃 검", "강철 방패", "우주선"]),
    ("FIRE DRAGON", ["불꽃 용", "rồng lửa"], ["얼음 물고기", "하얀 구름", "연필"]),
]


def main() -> None:
    cache_dir = Path(".lab/hf-cache")
    t0 = time.perf_counter()

    # 1. Phonetic + Dominant-part evaluation
    tp = fp = fn = tn = 0
    phonetic_details = []
    for a, b in PHONETIC_POS_PAIRS:
        q = normalize_name(a)
        res = match_name(q, latin_fold(q), b)
        hit = res is not None and res[1] >= 0.78
        tp += int(hit)
        fn += int(not hit)
        phonetic_details.append({"a": a, "b": b, "expected": True, "match": res})
    for a, b in PHONETIC_NEG_PAIRS:
        q = normalize_name(a)
        res = match_name(q, latin_fold(q), b)
        hit = res is not None and res[1] >= 0.78
        fp += int(hit)
        tn += int(not hit)
        phonetic_details.append({"a": a, "b": b, "expected": False, "match": res})

    p_prec = tp / max(1, tp + fp)
    p_rec = tp / max(1, tp + fn)
    p_f1 = 2 * p_prec * p_rec / max(1e-8, p_prec + p_rec)
    print(f"[Phase 1 - Phonetic/Dominant] Precision={p_prec:.3f} Recall={p_rec:.3f} F1={p_f1:.3f} (TP={tp}/{len(PHONETIC_POS_PAIRS)}, FP={fp}/{len(PHONETIC_NEG_PAIRS)})")

    # 2. Multilingual conceptual text retrieval (intfloat/multilingual-e5-small, MIT)
    encoder = MultilingualTextEncoder("e5-small", cache_dir=cache_dir)
    t_enc0 = time.perf_counter()
    concept_hits_1 = 0
    concept_total = 0
    concept_pos_cos = []
    concept_neg_cos = []
    for en_mark, pos_list, neg_list in CONCEPTUAL_QUERIES:
        pool = pos_list + neg_list
        q_vec = encoder.encode([en_mark], is_query=True)[0]
        p_vecs = encoder.encode(pool, is_query=False)
        sims = p_vecs @ q_vec
        for i in range(len(pos_list)):
            concept_pos_cos.append(float(sims[i]))
        for i in range(len(pos_list), len(pool)):
            concept_neg_cos.append(float(sims[i]))
        top1_idx = int(np.argmax(sims))
        concept_hits_1 += int(top1_idx < len(pos_list))
        concept_total += 1
    enc_ms = (time.perf_counter() - t_enc0) * 1000.0
    print(
        f"[Phase 1 - Multilingual E5-Small ({encoder.runtime.device})] "
        f"Top-1={concept_hits_1}/{concept_total} ({100*concept_hits_1/concept_total:.1f}%), "
        f"pos_cos={np.mean(concept_pos_cos):.3f} vs neg_cos={np.mean(concept_neg_cos):.3f}, total={enc_ms:.1f}ms"
    )

    # 3. End-to-end 4-axis monitoring risk classification test
    scorer = TrademarkMonitorScorer(applicant_whitelist=["핫와이드 주식회사", "HOTWIDE INC."], text_encoder=encoder)
    watched = TrademarkProfile(
        code="REG-HOTWIDE-01",
        name="HOTWIDE",
        applicant="핫와이드 주식회사",
        nice_classes=(9, 42),
        similar_groups=("G0901", "S4201"),
        vienna_codes=("01.01", "26.01"),
    )
    scenarios = [
        ("HIGH_conflict_cross_script", TrademarkProfile("PUB-001", "주식회사 핫와이드 코리아", "타사유한회사", nice_classes=(42,), similar_groups=("S4201",), vienna_codes=("01.01",), publication_date="2026-10-20"), 0.76, "HIGH"),
        ("SUPPRESSED_self_affiliate", TrademarkProfile("PUB-002", "HOTWIDE LABS", "핫와이드 주식회사", nice_classes=(9,), similar_groups=("G0901",), publication_date="2026-11-25"), 0.95, "SUPPRESSED"),
        ("LOW_different_goods", TrademarkProfile("PUB-003", "HOTWIDE", "농업법인", nice_classes=(31,), similar_groups=("G3101",), publication_date="2026-11-25"), 0.10, "LOW"),
        ("LOW_unrelated_mark", TrademarkProfile("PUB-004", "BLUE OCEAN", "해양테크", nice_classes=(9,), similar_groups=("G0901",), publication_date="2026-11-25"), 0.12, "LOW"),
    ]
    scenario_results = []
    scenario_pass = 0
    for name, cand, vis, expected_tier in scenarios:
        res = scorer.score_pair(watched, cand, visual_score=vis, as_of=date(2026, 12, 8))
        ok = res.risk_tier == expected_tier
        scenario_pass += int(ok)
        scenario_results.append({
            "scenario": name,
            "expected_tier": expected_tier,
            "actual_tier": res.risk_tier,
            "combined_score": res.combined_score,
            "phonetic_score": res.phonetic_score,
            "conceptual_score": res.conceptual_score,
            "goods_factor": res.goods_factor,
            "urgency": res.urgency,
            "reasons_ko": res.reasons_ko,
        })
    print(f"[Phase 1 - 4-Axis Risk Scenarios] Passed {scenario_pass}/{len(scenarios)}")

    report = {
        "device": f"{encoder.runtime.backend}:{encoder.runtime.device_name}",
        "phonetic_dominant": {
            "precision": round(p_prec, 4),
            "recall": round(p_rec, 4),
            "f1": round(p_f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "multilingual_e5_small": {
            "top1_hits": concept_hits_1,
            "total": concept_total,
            "top1_pct": round(100.0 * concept_hits_1 / concept_total, 1),
            "pos_cos_mean": round(float(np.mean(concept_pos_cos)), 4),
            "neg_cos_mean": round(float(np.mean(concept_neg_cos)), 4),
            "elapsed_ms": round(enc_ms, 1),
        },
        "risk_scenarios": {
            "passed": scenario_pass,
            "total": len(scenarios),
            "details": scenario_results,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("docs/monitoring-v3-benchmark.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
