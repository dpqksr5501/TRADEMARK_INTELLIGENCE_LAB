"""Unified multi-object trademark detector (fine-tuned Vienna DETR + optional open-vocab VLM grounder)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

from PIL import Image
import torch

from ..datasets.vienna import BY_SLUG
from ..runtime import amp_context, select_device


class ViennaObjectDetector:
    """Device-agnostic NMS-free detector supporting both fine-tuned Vienna models and COCO RF-DETR."""

    def __init__(self, model_dir: Path, *, device: str = "auto"):
        self.model_dir = Path(model_dir).resolve(strict=True)
        self.runtime = select_device(device)
        meta_path = self.model_dir / "vienna_detector_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.version = f"vienna-detr:{self.model_dir.name}"
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._processor = AutoImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model = AutoModelForObjectDetection.from_pretrained(
            str(self.model_dir), local_files_only=True, use_safetensors=True
        ).to(self.runtime.device).eval()

    def detect(self, image: Image.Image, *, threshold: float = 0.35, limit: int = 30) -> list[dict]:
        self._load()
        rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.runtime.device)
        with torch.inference_mode(), amp_context(self.runtime):
            outputs = self._model(pixel_values=pixel_values)
        decoded = self._processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=torch.tensor([[rgb.height, rgb.width]], device=self.runtime.device)
        )[0]

        id2label = self._model.config.id2label
        boxes = decoded["boxes"].float().cpu().tolist()
        labels = decoded["labels"].cpu().tolist()
        scores = decoded["scores"].float().cpu().tolist()

        detections = []
        for idx in sorted(range(len(scores)), key=lambda i: -scores[i]):
            x0, y0, x1, y1 = boxes[idx]
            clipped = [
                max(0, math.floor(x0)),
                max(0, math.floor(y0)),
                min(rgb.width, math.ceil(x1)),
                min(rgb.height, math.ceil(y1)),
            ]
            if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                continue
            slug = str(id2label[int(labels[idx])]).lower()
            vcat = BY_SLUG.get(slug)
            detections.append({
                "id": len(detections) + 1,
                "label": slug,
                "label_ko": vcat.ko if vcat else slug,
                "vienna_code": vcat.vienna_code if vcat else "",
                "score": round(float(scores[idx]), 4),
                "box": clipped,
            })
            if len(detections) >= limit:
                break
        return detections


class QwenVLMGrounder:
    """Optional offline Teacher / Auto-Labeler using Qwen2.5-VL-7B-Instruct (Apache-2.0).

    Designed for batch gazette indexing and difficult composite marks on >=12-16GB VRAM GPUs
    (NVIDIA CUDA or AMD ROCm). Parses structured JSON bounding boxes + Vienna labels + OCR text.
    """

    PROMPT = (
        "Analyze this trademark/logo image. Identify every distinct visual object, geometric shape, "
        "animal/plant/emblem symbol, and text block, even when overlapping. Return strict JSON array: "
        '[{"label": "short english name", "vienna_hint": "e.g. star/shield/crown/circle/text", '
        '"box_2d": [ymin, xmin, ymax, xmax]}]. Coordinates are normalized 0..1000.'
    )

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", *, cache_dir: Path | None = None, device: str = "auto"):
        self.model_id = model_id
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.runtime = select_device(device)
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        kwargs = {"cache_dir": self.cache_dir} if self.cache_dir else {}
        dtype = torch.bfloat16 if self.runtime.device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=dtype, **kwargs
        ).to(self.runtime.device).eval()

    def ground(self, image: Image.Image, max_new_tokens: int = 512) -> list[dict]:
        self._load()
        rgb = image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": self.PROMPT}]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[rgb], padding=True, return_tensors="pt").to(self.runtime.device)
        with torch.inference_mode():
            out_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = self._processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        match = re.search(r"\[.*\]", gen, re.DOTALL)
        if not match:
            return []
        try:
            raw_items = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        w, h = rgb.size
        results = []
        for item in raw_items:
            coords = item.get("box_2d")
            if not isinstance(coords, list) or len(coords) != 4:
                continue
            y0, x0, y1, x1 = coords
            box = [
                max(0, min(w, int(round(x0 * w / 1000)))),
                max(0, min(h, int(round(y0 * h / 1000)))),
                max(0, min(w, int(round(x1 * w / 1000)))),
                max(0, min(h, int(round(y1 * h / 1000)))),
            ]
            if box[0] < box[2] and box[1] < box[3]:
                results.append({
                    "id": len(results) + 1,
                    "label": str(item.get("label", "object"))[:64],
                    "vienna_hint": str(item.get("vienna_hint", ""))[:64],
                    "box": box,
                    "score": 1.0,
                })
        return results
