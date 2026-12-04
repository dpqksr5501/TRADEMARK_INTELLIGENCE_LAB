"""Small local image baselines and the frozen DINOv2 CPU encoder."""

from collections import deque
from hashlib import file_digest, sha256
from io import BytesIO
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_PIXELS = 3_000_000
MAX_SIDE = 4096
MAX_REGIONS = 12
DIMENSION = 384
MODEL_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
WEIGHTS_SHA = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
PREPROCESS_VERSION = 'rgb-white-exif-pad4-hf-center224-v2'
PROPOSAL_METHOD = 'border-hybrid'
_DCT = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])


def decode_image(raw: bytes) -> Image.Image:
    if not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise ValueError('Image must be at most 3 MiB.')
    try:
        with Image.open(BytesIO(raw), formats=('PNG', 'JPEG', 'WEBP')) as original:
            if (max(original.size) > MAX_SIDE or original.width * original.height > MAX_PIXELS
                    or getattr(original, 'is_animated', False)):
                raise ValueError('Use a still image up to 4096 pixels per side and 3 million pixels total.')
            rgba = ImageOps.exif_transpose(original).convert('RGBA')
            white = Image.new('RGBA', rgba.size, 'white')
            white.alpha_composite(rgba)
            return white.convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError('Use a readable PNG, JPEG or WebP image.') from error


def png_bytes(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, 'PNG')
    return stream.getvalue()


def thumbnail_bytes(image: Image.Image) -> bytes:
    preview = ImageOps.contain(image, (224, 224), method=Image.Resampling.LANCZOS) if max(image.size) > 224 else image
    stream = BytesIO()
    preview.save(stream, 'WEBP', quality=80, method=2)
    return stream.getvalue()


def pixel_hash(image: Image.Image) -> str:
    digest = sha256(f'RGB:{image.width}x{image.height}:'.encode('ascii'))
    digest.update(image.tobytes())
    return digest.hexdigest()


def perceptual_hash(image: Image.Image) -> str:
    gray = image.convert('L').resize((32, 32), Image.Resampling.LANCZOS)
    low = (_DCT @ np.asarray(gray, dtype=np.float64) @ _DCT.T).ravel()
    bits = [False, *(low[1:] > np.median(low[1:]))]
    return f'{sum(int(bit) << (63 - index) for index, bit in enumerate(bits)):016x}'


CAR_RETRY_SCORE = .25
CAR_CONTEXT_GAIN = .02


def car_search_box(box, size):
    """Keep context around a detected car, including the visible side of a clipped vehicle."""
    x, y, right, bottom = box
    width, height = size
    w, h = right - x, bottom - y
    if (x <= 2 or right >= width - 2) and w < h:
        side = round(1.5 * h)
        crop_w, crop_h = min(width, side), min(height, side)
        left = max(0, min(round((x + right - crop_w) / 2), width - crop_w))
        top = max(0, min(round((y + bottom - crop_h) / 2), height - crop_h))
        return (left, top, left + crop_w, top + crop_h)
    dx, dy = round(.25 * w), round(.25 * h)
    return (max(0, x - dx), max(0, y - dy), min(width, right + dx), min(height, bottom + dy))


def validate_regions(regions, size):
    width, height = size
    if len(regions) > MAX_REGIONS:
        raise ValueError(f'At most {MAX_REGIONS} regions are allowed.')
    seen = set()
    checked = []
    for roi in regions:
        if len(roi) != 4 or any(type(value) is not int for value in roi):
            raise ValueError('A region needs four integer pixel coordinates.')
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError('Region is empty or outside the oriented image.')
        box = tuple(roi)
        if box not in seen:
            checked.append(box)
            seen.add(box)
    return checked


def _components(mask, pixels=None, contrast=None):
    foreground = mask.copy()
    height, width = foreground.shape
    labels = np.zeros(foreground.shape, dtype=np.int16)
    components = []
    rows, cols = np.nonzero(foreground)
    if contrast is not None:
        order = np.argsort(-contrast[rows, cols], kind='stable')
        rows, cols = rows[order], cols[order]
    for row, col in zip(rows, cols, strict=True):
        if not foreground[row, col]:
            continue
        seed_color = pixels[row, col] if pixels is not None else None
        foreground[row, col] = False
        component_id = len(components) + 1
        queue = deque([(row, col)])
        area = 0
        x0 = x1 = col
        y0 = y1 = row
        while queue:
            y, x = queue.popleft()
            labels[y, x] = component_id
            area += 1
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < height and 0 <= nx < width and foreground[ny, nx]:
                    if seed_color is not None and np.abs(pixels[ny, nx] - seed_color).max() > 48:
                        continue
                    foreground[ny, nx] = False
                    queue.append((ny, nx))
        components.append((area, (x0, y0, x1 + 1, y1 + 1), (row, col)))
    return components, labels


def _split_components(foreground, pixels, contrast):
    components, parents = _components(foreground)
    color_parts, _ = _components(foreground, pixels, contrast)
    by_parent = {}
    for area, box, seed in color_parts:
        parent = parents[seed] - 1
        if area >= max(8, components[parent][0] * .15):
            by_parent.setdefault(parent, []).append((area, box))

    regions = []
    for index, (area, box, _) in enumerate(components):
        parts = by_parent.get(index, [])
        if len(parts) >= 2:
            regions.extend(parts)
        else:
            regions.append((area, box))
    return regions


def propose_regions(image, *, method=PROPOSAL_METHOD):
    """Suggest boxes from background contrast and optionally separate distinct colors."""
    view = image.copy()
    view.thumbnail((128, 128), Image.Resampling.LANCZOS)
    if method == 'white-threshold':
        components, _ = _components(np.asarray(view.convert('L')) < 212)
        regions = [(area, box) for area, box, _ in components]
    else:
        pixels = np.asarray(view.convert('RGB'), dtype=np.int16)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        background = np.median(border, axis=0).astype(np.int16)
        border_spread = np.quantile(np.abs(border - background).max(axis=1), .75)
        minimum = 20 if method == 'border-hybrid' else 28
        threshold = max(minimum, min(80, 3 * border_spread + 12))
        distance = np.abs(pixels - background).max(axis=2)
        foreground = distance >= threshold
        if method == 'border-hybrid':
            regions = _split_components(foreground, pixels, distance)
        else:
            components, _ = (_components(foreground, pixels, distance) if method == 'border-color'
                             else _components(foreground))
            regions = [(area, box) for area, box, _ in components]

    width, height = view.size
    boxes = []
    for area, (x0, y0, x1, y1) in sorted(regions, reverse=True)[:MAX_REGIONS]:
        if area >= 8:
            box = (x0 * image.width // width, y0 * image.height // height,
                   (x1 * image.width + width - 1) // width, (y1 * image.height + height - 1) // height)
            boxes.append(tuple(int(coord) for coord in box))
    return boxes


def unit_rows(values, expected_dim=None):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] < 16 or not np.isfinite(matrix).all():
        raise ValueError('Invalid image embeddings.')
    if expected_dim is not None and matrix.shape[1] != expected_dim:
        raise ValueError(f'Expected {expected_dim}-dimensional image embeddings, got {matrix.shape[1]}.')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Invalid image embeddings.')
    return matrix / norms


def model_canvas(image):
    # Bound the resize caused by a very narrow trademark or ROI before the official processor.
    width, height = image.size
    size = max(width, (height + 3) // 4), max(height, (width + 3) // 4)
    if size == image.size:
        return image, (0, 0)
    offset = (size[0] - width) // 2, (size[1] - height) // 2
    canvas = Image.new('RGB', size, 'white')
    canvas.paste(image, offset)
    return canvas, offset


class DinoEncoder:
    """Backward-compatible visual encoder supporting frozen DINOv2, SigLIP 2, and fine-tuned LoRA checkpoints."""

    def __init__(self, model_dir: Path, *, device: str = 'auto'):
        self.path = model_dir.resolve(strict=True)
        self._device_pref = device
        self._lock = Lock()
        self._model = None
        self._pluggable = None
        self.embed_dim = DIMENSION
        self.calibrator = None

        if (self.path / 'trademark_meta.json').exists():
            from ml.retrieval.encoders import PluggableVisualEncoder
            default_cache = Path(os.environ['LAB_HF_CACHE']) if 'LAB_HF_CACHE' in os.environ else (
                self.path.parents[1] / 'hf-cache' if (self.path.parents[1] / 'hf-cache').exists() else None
            )
            self._pluggable = PluggableVisualEncoder(
                'trademark-lora', checkpoint_dir=self.path, cache_dir=default_cache, device=device
            )
            self.version = self._pluggable.version
            self.embed_dim = self._pluggable.embed_dim
            self.calibrator = self._pluggable.calibrator
            return

        with (self.path / 'model.safetensors').open('rb') as weights:
            digest = file_digest(weights, 'sha256').hexdigest()
        configs = b''.join((self.path / filename).read_bytes()
                           for filename in ('config.json', 'preprocessor_config.json'))
        if digest == WEIGHTS_SHA:
            self.version = f'dinov2-small:{WEIGHTS_SHA}:{sha256(configs).hexdigest()}:{PREPROCESS_VERSION}'
        else:
            import json
            cfg = json.loads((self.path / 'config.json').read_text(encoding='utf-8'))
            self.embed_dim = int(cfg.get('hidden_size', cfg.get('vision_config', {}).get('hidden_size', DIMENSION)))
            model_type = cfg.get('model_type', 'vision')
            self.version = f'{model_type}-d{self.embed_dim}:{digest[:16]}:{sha256(configs).hexdigest()[:16]}:{PREPROCESS_VERSION}'

    def _forward(self, images):
        with self._lock:
            if self._model is None:
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                import torch
                from transformers import AutoImageProcessor, AutoModel
                from ml.runtime import select_device

                runtime = select_device(self._device_pref)
                self._device = runtime.device
                self._torch = torch
                self._processor = AutoImageProcessor.from_pretrained(self.path, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.path, local_files_only=True,
                                                        use_safetensors=True, trust_remote_code=False)
                self._model.to(self._device).eval()
            with self._torch.inference_mode():
                inputs = self._processor(images=[model_canvas(image)[0] for image in images], return_tensors='pt')
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                return self._model(**inputs).last_hidden_state.float().cpu().numpy()

    def embed(self, images):
        if self._pluggable is not None:
            return self._pluggable.embed(images)
        return unit_rows(self._forward(images)[:, 0, :], expected_dim=self.embed_dim)

    def wordmark_vector(self, image):
        if self._pluggable is not None:
            return self._pluggable.wordmark_vector(image)
        # Keep long text inside the official center crop, bounding the working canvas.
        if max(image.size) > 1024:
            image = image.copy()
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        side = max(1, round(max(image.size) * 256 / 220))
        canvas = Image.new('RGB', (side, side), 'white')
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return self.embed([canvas])[0]

    def shared_regions(self, image, regions):
        # The official processor resizes the short edge to 256, then center crops to 224.
        canvas, (pad_x, pad_y) = model_canvas(image)
        short = min(canvas.size)
        scaled_w, scaled_h = (edge * 256 // short for edge in canvas.size)
        left, top = (scaled_w - 224) // 2, (scaled_h - 224) // 2
        patch_map = self._forward([canvas])[0, 1:].reshape(16, 16, DIMENSION)
        centers = np.arange(16) * 14 + 7
        vectors = []
        for x0, y0, x1, y1 in regions:
            x0, x1 = ((edge + pad_x) * scaled_w / canvas.width - left for edge in (x0, x1))
            y0, y1 = ((edge + pad_y) * scaled_h / canvas.height - top for edge in (y0, y1))
            cols = np.flatnonzero((centers >= x0) & (centers < x1))
            rows = np.flatnonzero((centers >= y0) & (centers < y1))
            if len(rows) == 0 or len(cols) == 0:
                vectors.append(None)
                continue
            vector = patch_map[rows[:, None], cols[None, :]].mean(axis=(0, 1))
            vectors.append(unit_rows([vector])[0])
        return vectors
