"""Unified Hotwide Trademark & Design Analysis Orchestrator.

Connects every foundational module into one clean, lazy-loaded pipeline:
1. Input Auto-Router (clean_logo / real_photo / design_drawing)
2. Real-Photo Logo Gate (Apache-2.0 GroundingDINO / OWLv2 or zero-weight foreground fallback)
3. Dual-View Visual Encoding (Trademark LoRA v3 + Mirror-Theft Flip + IDAMA Design Edge Alignment)
4. Article 33 Distinctiveness Pre-Check + NCL 13-2026 Goods & Services Recommendation
5. 4-Axis Risk Assessment & Structured Legal Evidence Package
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

from ..monitoring.goods_recommender import NiceGoodsRecommender, check_distinctiveness
from ..monitoring.scorer import MultilingualTextEncoder, TrademarkMonitorScorer, TrademarkProfile
from ..retrieval.encoders import PluggableVisualEncoder
from ..runtime import recommend_model_tier, select_device
from .photo_gate import OpenLogoGate, crop_salient_foreground, to_design_edge_image
from .router import route_input_image


class HotwideTrademarkPipeline:
    """Single entry point for trademark clearance, real-photo counterfeit checks, and design matching."""

    def __init__(
        self,
        *,
        lora_dir: Path = Path(".lab/models/trademark-lora-v4"),
        hf_cache: Path = Path(".lab/hf-cache"),
        applicant_whitelist: Sequence[str] = (),
        enable_zero_shot_logo_gate: bool = False,
        device: str = "auto",
    ):
        self.lora_dir = Path(lora_dir)
        self.hf_cache = Path(hf_cache)
        self.device = device
        self.runtime = select_device(device)
        self.enable_zero_shot_logo_gate = enable_zero_shot_logo_gate

        self._visual: PluggableVisualEncoder | None = None
        self._text: MultilingualTextEncoder | None = None
        self._goods: NiceGoodsRecommender | None = None
        self._logo_gate: OpenLogoGate | None = None
        self._scorer: TrademarkMonitorScorer | None = None
        self._whitelist = tuple(applicant_whitelist)

    def _get_visual(self) -> PluggableVisualEncoder:
        if self._visual is None:
            self._visual = PluggableVisualEncoder(
                "trademark-lora", checkpoint_dir=self.lora_dir, cache_dir=self.hf_cache, device=self.device
            )
        return self._visual

    def _get_text(self) -> MultilingualTextEncoder:
        if self._text is None:
            self._text = MultilingualTextEncoder("e5-small", cache_dir=self.hf_cache, device=self.device)
        return self._text

    def _get_goods(self) -> NiceGoodsRecommender:
        if self._goods is None:
            self._goods = NiceGoodsRecommender(text_encoder=self._get_text())
        return self._goods

    def _get_scorer(self) -> TrademarkMonitorScorer:
        if self._scorer is None:
            self._scorer = TrademarkMonitorScorer(
                applicant_whitelist=self._whitelist, text_encoder=self._get_text()
            )
        return self._scorer

    def _get_logo_gate(self) -> OpenLogoGate:
        if self._logo_gate is None:
            self._logo_gate = OpenLogoGate(cache_dir=self.hf_cache, device=self.device)
        return self._logo_gate

    def dual_view_embeddings(self, image: Image.Image) -> dict[str, np.ndarray]:
        """Compute Identity (orig + mirrored) and IDAMA Edge/Shape vectors for counterfeit & design retrieval."""
        vis = self._get_visual()
        rgb = image.convert("RGB")
        mirrored = ImageOps.mirror(rgb)
        edge_view = to_design_edge_image(rgb)
        vecs = vis.embed([rgb, mirrored, edge_view], batch_size=3)
        return {
            "identity": vecs[0],
            "mirrored": vecs[1],
            "edge_shape": vecs[2],
        }

    def compare_visual_pair(self, query_img: Image.Image, target_img: Image.Image, *, route: str = "clean_logo") -> dict:
        """Compare two images across Identity, Mirror-Theft, and IDAMA Edge/Shape views."""
        q = self.dual_view_embeddings(query_img)
        t = self.dual_view_embeddings(target_img)
        id_sim = float(q["identity"] @ t["identity"])
        mirror_sim = float(q["mirrored"] @ t["identity"])
        edge_sim = float(q["edge_shape"] @ t["edge_shape"])

        if route == "design_drawing":
            # For design patents (real photo <-> B&W drawing), edge morphology carries primary weight.
            effective = max(edge_sim, 0.55 * edge_sim + 0.45 * id_sim)
        else:
            effective = max(id_sim, 0.96 * mirror_sim, 0.88 * edge_sim)

        return {
            "effective_visual_score": round(effective, 4),
            "identity_sim": round(id_sim, 4),
            "mirror_theft_sim": round(mirror_sim, 4),
            "idama_edge_sim": round(edge_sim, 4),
        }

    def analyze_submission(
        self,
        *,
        image: Image.Image | None = None,
        mark_name: str = "",
        business_description: str = "",
        watched_profile: TrademarkProfile | None = None,
        candidate_profile: TrademarkProfile | None = None,
        watched_image: Image.Image | None = None,
    ) -> dict:
        """Run the full Hotwide screening & monitoring pipeline and return a structured evidence package."""
        package: dict = {
            "runtime_profile": recommend_model_tier(self.runtime),
            "route": None,
            "extracted_regions": [],
            "distinctiveness": None,
            "recommended_goods": [],
            "visual_comparison": None,
            "monitor_assessment": None,
        }

        active_crop = image
        route_str = "clean_logo"
        if image is not None:
            decision = route_input_image(image)
            route_str = decision.route
            package["route"] = asdict(decision)
            if decision.route == "real_photo":
                if self.enable_zero_shot_logo_gate:
                    crops = self._get_logo_gate().extract_logo_crops(image)
                else:
                    fg_crop, fg_box = crop_salient_foreground(image)
                    crops = [{"id": 1, "label": "salient_foreground", "score": 0.5, "box": fg_box, "crop": fg_crop}]
                package["extracted_regions"] = [
                    {"id": c["id"], "label": c["label"], "score": c["score"], "box": c["box"]} for c in crops
                ]
                active_crop = crops[0]["crop"]

        if mark_name:
            package["distinctiveness"] = asdict(check_distinctiveness(mark_name))

        if business_description:
            package["recommended_goods"] = self._get_goods().recommend(business_description, top_k=3)

        visual_score = 0.0
        if active_crop is not None and watched_image is not None:
            vis_cmp = self.compare_visual_pair(active_crop, watched_image, route=route_str)
            package["visual_comparison"] = vis_cmp
            visual_score = vis_cmp["effective_visual_score"]

        if watched_profile is not None and candidate_profile is not None:
            assess = self._get_scorer().score_pair(watched_profile, candidate_profile, visual_score=visual_score)
            package["monitor_assessment"] = asdict(assess)

        return package
