"""Unit tests verifying vendor-neutral architecture, dynamic embedding dimensions, phonetic search, and leakage checks."""

from __future__ import annotations

import numpy as np

from ml.datasets.build_brand_db import assign_split
from ml.datasets.vienna import BY_SLUG, VIENNA_CATEGORIES
from ml.licenses import LICENSE_REGISTRY, require_commercial_safe
from ml.retrieval.evaluate import audit_leakage
from ml.retrieval.losses import PlattCalibrator
from ml.retrieval.reranker import dense_patch_maxsim, grid_box_to_pixels
from read_api.image_index import matrix
from read_api.names import latin_fold, match_name, normalize_name, phonetic_key
from read_api.vision import unit_rows


def test_dynamic_embedding_dimensions():
    for dim in (384, 512, 768):
        raw = np.random.default_rng(42).normal(size=(4, dim)).astype(np.float32)
        normed = unit_rows(raw, expected_dim=dim)
        assert normed.shape == (4, dim)
        assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)
        blk = matrix(normed)
        assert blk.shape == (4, dim)
        assert not blk.flags.writeable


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


if __name__ == "__main__":
    test_dynamic_embedding_dimensions()
    test_multilingual_and_phonetic_name_matching()
    test_dense_patch_maxsim_reranker()
    test_platt_calibrator()
    test_brand_disjoint_leakage_audit()
    test_vienna_taxonomy_and_licenses()
    test_faiss_ann_index_and_persistence()
    print("All architecture unit tests PASSED!")
