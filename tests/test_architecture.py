"""Unit tests verifying vendor-neutral architecture, dynamic embedding dimensions, phonetic search, and leakage checks."""

from __future__ import annotations

import numpy as np

from ml.datasets.build_brand_db import assign_split
from ml.datasets.vienna import BY_SLUG, VIENNA_CATEGORIES
from ml.licenses import LICENSE_REGISTRY, require_commercial_safe
from ml.retrieval.evaluate import audit_leakage
from ml.retrieval.losses import PlattCalibrator
from ml.retrieval.reranker import dense_patch_maxsim, grid_box_to_pixels
from ml.retrieval.names import latin_fold, match_name, normalize_name, phonetic_key
from ml.retrieval.vision import unit_rows


def test_dynamic_embedding_dimensions():
    for dim in (384, 512, 768):
        raw = np.random.default_rng(42).normal(size=(4, dim)).astype(np.float32)
        normed = unit_rows(raw, expected_dim=dim)
        assert normed.shape == (4, dim)
        assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)
        try:
            unit_rows(raw, expected_dim=dim + 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for mismatched embedding dimension.")


def test_multilingual_and_phonetic_name_matching():
    # Vietnamese diacritic folding
    q = normalize_name("Dang Quang")
    res = match_name(q, latin_fold(q), "Đăng Quang")
    assert res is not None and res[0] == "latin-fold"

    # Cross-lingual phonetic matching (KAFE <-> CAFE, PHARM <-> FARM)
    assert phonetic_key("KAFE") == phonetic_key("CAFE")
    assert phonetic_key("PHARM") == phonetic_key("FARM")
    res_p = match_name("kafe", "kafe", "CAFE")
    assert res_p is not None and res_p[0] == "phonetic" and res_p[1] >= 0.90


def test_dense_patch_maxsim_reranker():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(16, 16, 64)).astype(np.float32)
    b = a.copy()
    score_same, qbox, cbox = dense_patch_maxsim(a, b)
    assert score_same > 0.99
    assert qbox is not None and cbox is not None
    px = grid_box_to_pixels(qbox, (16, 16), (320, 320))
    assert 0 <= px[0] < px[2] <= 320 and 0 <= px[1] < px[3] <= 320

    c = rng.normal(size=(16, 16, 64)).astype(np.float32)
    score_diff, _, _ = dense_patch_maxsim(a, c)
    assert score_same > score_diff + 0.3


def test_platt_calibrator():
    cal = PlattCalibrator()
    pos = np.array([0.82, 0.85, 0.89, 0.91, 0.94, 0.88])
    neg = np.array([0.35, 0.42, 0.48, 0.51, 0.55, 0.58])
    info = cal.fit(pos, neg, target_fpr=0.05)
    assert info["threshold_fpr05"] < 0.70
    assert cal.predict_proba(0.90) > 0.85
    assert cal.predict_proba(0.40) < 0.15


def test_brand_disjoint_leakage_audit():
    splits = {assign_split(f"brand:{i}") for i in range(100)}
    assert splits == {"train", "val", "test"}
    clean_manifest = {
        "records": [
            {"brand_id": "a", "split": "train", "pixel_sha": "p1"},
            {"brand_id": "b", "split": "val", "pixel_sha": "p2"},
            {"brand_id": "c", "split": "test", "pixel_sha": "p3"},
        ]
    }
    assert audit_leakage(clean_manifest)["leakage_free"] is True
    dirty_manifest = {
        "records": [
            {"brand_id": "a", "split": "train", "pixel_sha": "p1"},
            {"brand_id": "a", "split": "test", "pixel_sha": "p2"},
        ]
    }
    assert audit_leakage(dirty_manifest)["leakage_free"] is False


def test_vienna_taxonomy_and_licenses():
    assert len(VIENNA_CATEGORIES) == 16
    assert "star" in BY_SLUG and "shield" in BY_SLUG and "text_block" in BY_SLUG
    for asset_id in ("facebook/dinov2-with-registers-base", "google/siglip2-base-patch16-224", "Roboflow/rf-detr-small", "facebookresearch/faiss"):
        entry = require_commercial_safe(asset_id)
        assert entry.commercial_safe
    from ml.detection.detector import QwenVLMGrounder

    try:
        QwenVLMGrounder("Qwen/Qwen2.5-VL-3B-Instruct", device="cpu")
    except PermissionError:
        pass
    else:
        raise AssertionError("Research-license model was accepted by the grounder.")
    assert len(LICENSE_REGISTRY) >= 11


def test_faiss_ann_index_and_persistence():
    import tempfile
    from pathlib import Path
    from ml.retrieval.ann_index import ScalableVectorIndex

    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(256, 512)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    codes = [f"TM-{i:04d}" for i in range(256)]

    for backend in ("numpy", "flat", "hnsw"):
        idx = ScalableVectorIndex(512, backend=backend).build(vecs, codes)
        hits = idx.search(vecs[42], k=5)
        assert hits[0][1] == "TM-0042" and hits[0][0] > 0.99

    idx = ScalableVectorIndex(512, backend="hnsw").build(vecs, codes)
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp) / "ann"
        idx.save(save_dir)
        reloaded = ScalableVectorIndex.load(save_dir)
        hits = reloaded.search(vecs[17], k=3)
        assert hits[0][1] == "TM-0017" and hits[0][0] > 0.99


def test_v3_monitoring_and_runtime_tiers():
    from datetime import date
    from ml.monitoring.scorer import (
        TrademarkMonitorScorer,
        TrademarkProfile,
        opposition_urgency,
        rrf_fuse,
        similar_group_overlap,
    )
    from ml.runtime import RuntimeInfo, recommend_model_tier
    from ml.retrieval.names import extract_dominant_part

    # Dominant-part (요부) extraction
    assert extract_dominant_part("주식회사 핫와이드 코리아") == "핫와이드"
    assert extract_dominant_part("STARBUCKS COFFEE CO., LTD.") == "starbucks"

    # Korean <-> English cross-script phonetic matching
    for a, b in (("HOTWIDE", "주식회사 핫와이드 코리아"), ("STARBUCKS", "스타벅스 커피"), ("삼성", "SAMSUNG"), ("신라", "실라")):
        q = normalize_name(a)
        m = match_name(q, latin_fold(q), b)
        assert m is not None and m[1] >= 0.85, f"Expected match for {a} vs {b}, got {m}"

    # Similar group & cross-class conflict rules
    g_same, _ = similar_group_overlap((9,), ("G0901",), (9,), ("G0901",))
    g_cross, _ = similar_group_overlap((9,), ("G0901",), (42,), ("S4201",))
    g_diff, _ = similar_group_overlap((9,), ("G0901",), (31,), ("G3101",))
    assert g_same == 1.0 and g_cross == 0.85 and g_diff == 0.15

    # Opposition D-Day urgency
    assert opposition_urgency("2026-10-15", as_of=date(2026, 12, 8))["urgency"] == "CRITICAL"
    assert opposition_urgency("2026-11-20", as_of=date(2026, 12, 8))["urgency"] == "NORMAL"

    # RRF fusion
    fused = rrf_fuse([["A", "B", "C"], ["B", "A", "D"]])
    assert fused[0][0] in ("A", "B")

    # Self-affiliate suppression & high-risk conflict
    scorer = TrademarkMonitorScorer(applicant_whitelist=["핫와이드 주식회사"])
    watched = TrademarkProfile("REG-1", "HOTWIDE", "핫와이드 주식회사", nice_classes=(9,), similar_groups=("G0901",))
    own = TrademarkProfile("PUB-OWN", "HOTWIDE LABS", "핫와이드 주식회사", nice_classes=(9,), similar_groups=("G0901",))
    rival = TrademarkProfile("PUB-RIVAL", "주식회사 핫와이드 코리아", "타사", nice_classes=(42,), similar_groups=("S4201",))
    assert scorer.score_pair(watched, own, visual_score=0.95).risk_tier == "SUPPRESSED"
    assert scorer.score_pair(watched, rival, visual_score=0.78).risk_tier == "HIGH"

    # Adaptive hardware tier advisor (works identically for unknown company NVIDIA CUDA / AMD ROCm / CPU)
    assert recommend_model_tier(RuntimeInfo("cuda:0", "cuda", "NVIDIA L4", 24.0, 6, "bfloat16"))["tier"] == "enterprise-gpu-16gb+"
    assert recommend_model_tier(RuntimeInfo("cuda:0", "cuda", "NVIDIA RTX 4060", 8.0, 6, "bfloat16"))["tier"] == "mid-gpu-8gb"
    assert recommend_model_tier(RuntimeInfo("cpu", "cpu", "CPU", 0.0, 4, "float32"))["tier"] == "cpu-or-low-vram"


def test_v4_router_idama_distinctiveness_and_feedback():
    import tempfile
    from pathlib import Path
    from PIL import Image, ImageDraw
    from ml.monitoring.goods_recommender import check_distinctiveness
    from ml.pipeline.photo_gate import crop_salient_foreground, to_design_edge_image
    from ml.pipeline.router import route_input_image
    from ml.retrieval.feedback_loop import FeedbackStore

    # 1. Clean digital logo route
    logo = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(logo).ellipse([60, 60, 196, 196], fill=(220, 40, 40))
    assert route_input_image(logo).route == "clean_logo"

    # 2. Design patent B&W line drawing route
    drawing = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(drawing).rectangle([70, 50, 186, 206], outline=(10, 10, 10), width=3)
    assert route_input_image(drawing).route == "design_drawing"

    # 3. Cluttered photographic scene route
    rng = np.random.default_rng(1)
    photo_arr = rng.integers(30, 225, size=(256, 256, 3), dtype=np.uint8)
    photo = Image.fromarray(photo_arr, mode="RGB")
    assert route_input_image(photo).route == "real_photo"

    # 4. IDAMA edge & foreground crop
    edge = to_design_edge_image(logo)
    assert edge.mode == "RGB" and edge.size == logo.size
    fg, box = crop_salient_foreground(logo)
    assert fg.width > 32 and box[2] > box[0]

    # 5. Article 33 distinctiveness check
    assert check_distinctiveness("맛있는 김치").status == "HIGH_REFUSAL_RISK"
    assert check_distinctiveness("핫와이드").status == "DISTINCTIVE"

    # 6. Feedback store persistence
    with tempfile.TemporaryDirectory() as tmp:
        store = FeedbackStore(Path(tmp) / "fb.jsonl")
        store.add("a.png", "b.png", "false_positive", reviewer="attorney")
        rows = store.load_all()
        assert len(rows) == 1 and rows[0].label == "false_positive"


def test_projective_badge_seed_and_coverage():
    from PIL import Image
    from ml.pipeline.photo_challenge import project_badge

    background = Image.new("RGB", (640, 480), (20, 20, 20))
    logo = Image.new("RGB", (177, 96), (170, 50, 30))
    for area in (0.03, 0.05, 0.08):
        scene, box = project_badge(background, logo, np.random.default_rng(23), area)
        repeat, repeat_box = project_badge(background, logo, np.random.default_rng(23), area)
        assert scene.tobytes() == repeat.tobytes() and box == repeat_box
        assert 0 < box[0] < box[2] < scene.width and 0 < box[1] < box[3] < scene.height
        coverage = (np.asarray(scene) != np.asarray(background)).any(axis=-1).mean()
        assert abs(coverage - area) < 0.001


if __name__ == "__main__":
    test_dynamic_embedding_dimensions()
    test_multilingual_and_phonetic_name_matching()
    test_dense_patch_maxsim_reranker()
    test_platt_calibrator()
    test_brand_disjoint_leakage_audit()
    test_vienna_taxonomy_and_licenses()
    test_faiss_ann_index_and_persistence()
    test_v3_monitoring_and_runtime_tiers()
    test_v4_router_idama_distinctiveness_and_feedback()
    test_projective_badge_seed_and_coverage()
    print("All architecture unit tests PASSED!")
