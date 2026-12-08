"""Pinned, opt-in CPU detectors for ordinary photos."""

from hashlib import file_digest
from base64 import b64encode
from io import BytesIO
import math
import os
from threading import Lock


RTDETR_REVISION = 'ac77a11ff0170a41b771c03264987f8ce2b0d753'
RTDETR_SHA = 'fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093'
RTDETR_FILES = {
    'model.safetensors': RTDETR_SHA,
    'config.json': '8493be71f51a1c0a741f8f71ec151039227579379de7bcba047c0470d9320c3c',
    'preprocessor_config.json': 'ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a',
}
RFDETR_REVISION = '9f201577d9415f0378084748d27e68586e6b3600'
RFDETR_FILES = {
    'model.safetensors': '497b1dbcc8f9d115b806fb82d140d7e22e5b5c3fba45abefef39dd4f99c1f737',
    'config.json': 'bee6f42c3ab26f9c11064a72080d87c6298d7b7fa0b49c0403ddb4db22020071',
    'preprocessor_config.json': 'd7a4562ce4ebbbba4904e82edcb415f3f7637c0b9e98752d2cbc6a06bdf25740',
}
RFDETR_SMALL_REVISION = '3bdc465063270f99769da5a1b4c00c68bd2d439d'
RFDETR_SMALL_FILES = {
    'model.safetensors': '2bfab2fa5f5fcc4870e756c8dc8d2d5acca3a68ffcc0f7e84972661873eb5a1d',
    'config.json': 'cbc9ccde8860c7587c0672cd4df1e9ae2ee93112fef853283435e95dd7e0a595',
    'preprocessor_config.json': 'dba1fb5bb4d70d94b3495b7bcb1f881bc61d42c73433fcec13be34c523550a0b',
}
RFDETR_SEG_SMALL_REVISION = 'f4dbd7b1421861b638a68ceb50dbde7d64395307'
RFDETR_SEG_SMALL_FILES = {
    'model.safetensors': '1cfe10da7c4f13453d4ebb061f73e856fbbf563ca2e09d9035e0826d7c982a5b',
    'config.json': 'ed122e9233d559ab8b8552e192cda5e57a87d2ccb30d7f926ead280f0ee819aa',
    'preprocessor_config.json': 'd7a4562ce4ebbbba4904e82edcb415f3f7637c0b9e98752d2cbc6a06bdf25740',
}
DETECTOR_SCORE = .35
REVIEW_SCORE = .20
MAX_BOXES = 12
SCENE_LIMIT = 50
LABEL_ALIASES = {'motorbike': 'motorcycle'}


class PhotoDetector:
    def __init__(self, path, *, device: str = 'auto'):
        self.path = path.resolve(strict=True)
        self._device_pref = device
        self.is_vienna = (self.path / 'vienna_detector_meta.json').exists()
        if self.is_vienna:
            self.segmenter = False
            self.supports_high_detail = False
            self.version = f'vienna-detr:{self.path.name}'
            self._lock = Lock()
            self._model = None
            return
        with (self.path / 'config.json').open('rb') as source:
            config = file_digest(source, 'sha256').hexdigest()
        if config == RTDETR_FILES['config.json']:
            name, files = 'rtdetr-r18vd', RTDETR_FILES
        elif config == RFDETR_FILES['config.json']:
            name, files = 'rf-detr-nano', RFDETR_FILES
        elif config == RFDETR_SMALL_FILES['config.json']:
            name, files = 'rf-detr-small', RFDETR_SMALL_FILES
        elif config == RFDETR_SEG_SMALL_FILES['config.json']:
            name, files = 'rf-detr-seg-small', RFDETR_SEG_SMALL_FILES
        else:
            raise ValueError('Unsupported photo detector configuration.')
        self.segmenter = files is RFDETR_SEG_SMALL_FILES
        self.supports_high_detail = files is RFDETR_SMALL_FILES
        self.version = f'{name}:{files["model.safetensors"]}'
        for filename, expected in files.items():
            with (self.path / filename).open('rb') as source:
                if file_digest(source, 'sha256').hexdigest() != expected:
                    raise ValueError(f'{name} {filename} SHA-256 mismatch.')
        self._lock = Lock()
        self._model = None

    def boxes(self, image, limit=MAX_BOXES, threshold=DETECTOR_SCORE, *, high_detail=False):
        objects = self.objects(image, limit, threshold, high_detail=high_detail)
        return [(obj['box'], obj['label'], obj['score']) for obj in objects]

    def objects(self, image, limit=SCENE_LIMIT, threshold=DETECTOR_SCORE, *, include_masks=False, high_detail=False):
        if high_detail and not self.supports_high_detail:
            raise ValueError('The 640-pixel profile requires RF-DETR Small.')
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoImageProcessor, AutoModelForObjectDetection
                from ml.runtime import select_device

                runtime = select_device(self._device_pref)
                self._device = runtime.device
                self._torch = torch
                self._processor = AutoImageProcessor.from_pretrained(self.path, local_files_only=True)
                factory = AutoModelForObjectDetection
                if self.segmenter:
                    from transformers import RfDetrForInstanceSegmentation
                    factory = RfDetrForInstanceSegmentation
                self._model = factory.from_pretrained(self.path, local_files_only=True,
                    use_safetensors=True, trust_remote_code=False).to(self._device).eval()
            with self._torch.inference_mode():
                resize = {'size': {'height': 640, 'width': 640}} if high_detail else {}
                inputs = self._processor(images=image, return_tensors='pt', **resize)
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                outputs = self._model(**inputs)
                decoded = self._processor.post_process_object_detection(outputs, threshold=threshold,
                    target_sizes=[(image.height, image.width)])[0]
                masks = None
                if include_masks and self.segmenter:
                    # Same ranked query/class indices as the processor, including when two scores tie.
                    # Keep native mask resolution. Never allocate a source-size image per instance.
                    logits = outputs.logits[0]
                    indices = logits.sigmoid().flatten().topk(logits.shape[0]).indices
                    masks = outputs.pred_masks[0][indices[:len(decoded['scores'])] // logits.shape[1]]
            labels = self._model.config.id2label

        detections = []
        ordered = sorted(range(len(decoded['scores'])), key=lambda i: -float(decoded['scores'][i]))
        for i in ordered:
            box, label, score = decoded['boxes'][i].tolist(), int(decoded['labels'][i]), float(decoded['scores'][i])
            x0, y0, x1, y1 = box
            clipped = (max(0, math.floor(x0)), max(0, math.floor(y0)),
                       min(image.width, math.ceil(x1)), min(image.height, math.ceil(y1)))
            if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                name = labels[label].lower()
                obj = {'id': len(detections) + 1, 'box': clipped, 'label': LABEL_ALIASES.get(name, name), 'score': score}
                if masks is not None:
                    obj['mask_png'] = mask_png(masks[i])
                detections.append(obj)
                if len(detections) == limit:
                    break
        return detections


def mask_png(logits):
    from PIL import Image

    mask = Image.fromarray((logits > 0).numpy().astype('uint8'))
    if not mask.getbbox():
        return None
    mask.putpalette([0, 0, 0, 0, 195, 172])
    stream = BytesIO()
    mask.save(stream, format='PNG', bits=1, transparency=0)
    return b64encode(stream.getvalue()).decode('ascii')
