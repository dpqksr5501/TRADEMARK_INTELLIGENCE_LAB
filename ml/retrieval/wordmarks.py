"""Read short wordmarks locally and compare the transcription with registered names."""
import os
from hashlib import file_digest
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz.fuzz import ratio

from .names import word_key


EMBLEM_REVISION = 'ocr-layout-v1'


def check_weights(directory):
    expected = {
        'ocr/model.safetensors': 'd636a01a66c6efd9f344865fd43111f8d12098131e4d416c6c7488e1022fb162',
        'ocr/config.json': '96481635294a6f65675f454e45367e43e375a559949f7dfddbe5d72cbd343404',
        'ocr/preprocessor_config.json': 'b2ec2b91bcdbe548bee7aae5952921a36377caececf74705280df82dbb637d3d',
        'ocrdet/model.safetensors': 'c49eea87d579f931c79bf29ac1ffb1b3166f86f6811b8e46b982bb66e3f0f287',
        'ocrdet/config.json': 'f4f66922bfb21ce8be118fee59f8f7b0fddbfed950041d45dd234f92c8862acd',
        'ocrdet/preprocessor_config.json': '0246cb8d114eec1447a9c358a1db636dcb8f315718d9781e0937f70a89a56900',
    }
    for name, digest in expected.items():
        with (Path(directory) / name).open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unexpected PP-OCRv5 artifact: {name}.')


def _emblem_pixels(image):
    view = image.copy()
    view.thumbnail((400, 400), Image.Resampling.LANCZOS)
    rgb = np.asarray(view.convert('RGB'), dtype=np.int16)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    return view.size, rgb, np.abs(rgb - np.median(border, axis=0)).max(axis=2) > 32


def _foreground_bounds(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _scale_box(box, small, large):
    return tuple(round(value * target / source) for value, source, target in zip(box, small * 2, large * 2))


def _legacy_emblem(foreground, bounds):
    left, top, right, bottom = bounds
    height, width = bottom - top, right - left
    box = bounds
    if width > 1.55 * height:
        ink_count = int(foreground.sum())
        blank = ~foreground[top:bottom, left:right].any(0)
        changes = np.diff(np.pad(blank.astype(int), 1))
        choices = []
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if end - start < max(2, height * .035):
                continue
            for x0, x1 in ((left, left + start), (left + end, right)):
                y, x = np.nonzero(foreground[top:bottom, x0:x1])
                if len(x) < .035 * ink_count:
                    continue
                w, h = int(x.max() - x.min() + 1), int(y.max() - y.min() + 1)
                if not (.46 <= w/h <= 1.65 and h >= .70*height and w <= .50*width):
                    continue
                strength = (end-start)/height - .20*abs(np.log(w/h)) + .12*h/height
                choices.append((strength, (x0+int(x.min()), top+int(y.min()), x0+int(x.max())+1, top+int(y.max())+1)))
        if not choices:
            return None
        box = max(choices, key=lambda candidate: candidate[0])[1]
    elif height > 1.8 * width:
        return None
    return box


def emblem_box(image):
    """Find a symbol using the original whitespace-only method for baseline comparisons."""
    view_size, _, foreground = _emblem_pixels(image)
    bounds = _foreground_bounds(foreground)
    box = _legacy_emblem(foreground, bounds) if bounds is not None else None
    return _scale_box(box, view_size, image.size) if box is not None else None


def _ocr_regions(words, full_size, view_size, shape):
    regions = np.zeros(shape, dtype=np.float32)
    for word in words:
        if word['confidence'] < .53 or sum(char.isalnum() for char in word['text']) < 2:
            continue
        left, top, right, bottom = _scale_box(word['box'], full_size, view_size)
        if right <= 0 or bottom <= 0:
            continue
        area = regions[max(0, top):min(view_size[1], bottom), max(0, left):min(view_size[0], right)]
        np.maximum(area, word['confidence'], out=area)
    return regions


def select_emblem(image, words):
    """Score whitespace and OCR-based cuts while preserving the whole-image descriptor."""
    view_size, rgb, foreground = _emblem_pixels(image)
    bounds = _foreground_bounds(foreground)
    if bounds is None:
        return None
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if min(width, height) < 8:
        box = _legacy_emblem(foreground, bounds)
        return _scale_box(box, view_size, image.size) if box else None
    text = _ocr_regions(words, image.size, view_size, foreground.shape)
    text_ink = (text > .52) & foreground
    ink_count = int(foreground.sum())
    scores = {}

    def offer(part, rest, gap, horizontal):
        box, other = _foreground_bounds(part), _foreground_bounds(rest)
        count = int(part.sum())
        if box is None or other is None or not .028 * ink_count <= count <= .78 * ink_count:
            return
        w, h = box[2] - box[0], box[3] - box[1]
        other_w, other_h = other[2] - other[0], other[3] - other[1]
        if h < 8 or w < 5 or not .23 <= w / h <= 2.7:
            return
        if horizontal and (h < .55 * other_h or w > .87 * other_w):
            return
        if not horizontal and (other_w / other_h < 2.2 or h < .78 * other_h or w < .23 * other_w):
            return
        text_overlap = float(np.sum(part * text)) / count
        if text_overlap > .38:
            return
        rest_text = float(np.sum(rest * text)) / int(rest.sum())
        color_gap = np.abs(np.median(rgb[part], axis=0) - np.median(rgb[rest], axis=0)).max() / 255
        text_band = min(1., max(0., (other_w / other_h - 1.25) / 3.))
        score = (.20 * text_band + .40 * color_gap + .30 * rest_text - .75 * text_overlap
                 + .20 * min(1.2, h / other_h) + min(.18, count / ink_count * .5)
                 + min(.14, gap * .8) - .10 * abs(np.log(w / h)))
        scores[box] = max(scores.get(box, -np.inf), score)

    for axis, (start, end, across) in enumerate(((left, right, height), (top, bottom, width))):
        occupied = foreground.any(axis=axis)[start:end]
        edges = np.diff(np.pad((~occupied).astype(np.int8), 1))
        for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            if last - first < max(2, .024 * across):
                continue
            part = foreground.copy()
            if axis == 0:
                part[:, start + first:] = False
            else:
                part[start + first:, :] = False
            rest = foreground & ~part
            gap = (last - first) / across
            offer(part, rest, gap, axis == 0)
            offer(rest, part, gap, axis == 0)
    if text_ink.sum() >= .18 * ink_count:
        offer(foreground & ~text_ink, text_ink, .045, width > height)
    if scores:
        box = max(scores, key=scores.get)
        if scores[box] >= .36:
            return _scale_box(box, view_size, image.size)
    box = bounds if not text_ink.any() and .22 <= width / height <= 2.4 else _legacy_emblem(foreground, bounds)
    return _scale_box(box, view_size, image.size) if box else None


def paired_words(words, indexed):
    return max((name_match(words, other['text']) * other['confidence'] for other in indexed), default=0.)


def describe_wordmark(image, encoder, reader):
    whole = encoder.wordmark_vector(image)
    words = reader.read(image)
    box = select_emblem(image, words)
    symbol = None
    if box and box[2] > box[0] and box[3] > box[1]:
        symbol = whole if box == (0, 0, *image.size) else encoder.wordmark_vector(image.crop(box))
    return whole, symbol, words


def compare_wordmarks(query, candidate, name, aliases=()):
    whole, symbol, words = query
    stored, emblem, text = candidate
    visual = compare_wordmark_visual(whole, stored, symbol, emblem)
    return score_wordmark(visual, words, text, name, aliases)


def compare_wordmark_visual(whole, stored, symbol, emblem):
    visual = float(np.clip(whole @ stored, -1, 1))
    if symbol is not None and emblem is not None:
        visual = max(visual, float(np.clip(symbol @ emblem, -1, 1)) - .03)
    return visual


def score_wordmark(visual, words, text, name, aliases=()):
    lexical = max(name_match(words, name), paired_words(words, text))
    if words and aliases:
        keys = {word_key(alias) for alias in aliases}
        alias_confidence = max((word['confidence'] for word in words
                                if sum(char.isalnum() for char in word['text']) >= 3
                                and word_key(word['text']) in keys), default=0.)
        lexical = max(lexical, .90 * alias_confidence)
    return visual + .70 * lexical * (1 - visual) if lexical >= .65 else visual


def name_match(words, name):
    target = word_key(name)
    best = 0.
    for word in words:
        key = word_key(word['text'])
        if len(key) >= 2 and target:
            best = max(best, ratio(key, target) / 100 * word['confidence'])
    return best


class WordmarkReader:
    def __init__(self, directory):
        import cv2
        import torch
        from transformers import AutoImageProcessor, PPOCRV5MobileDetForObjectDetection, PPOCRV5MobileRecForTextRecognition
        self.torch = torch
        cv2.setNumThreads(1)
        torch.set_num_threads(int(os.environ.get('LAB_CPU_THREADS', 2)))
        self.processors, self.models = {}, {}
        for name, cls in [('ocr', PPOCRV5MobileRecForTextRecognition), ('ocrdet', PPOCRV5MobileDetForObjectDetection)]:
            path = Path(directory) / name
            self.processors[name] = AutoImageProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            self.models[name] = cls.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()

    def read(self, image):
        # Small wordmarks still need sufficient pixels per character. Cap the longest edge.
        view = image.convert('RGB')
        view.thumbnail((800, 800), Image.Resampling.LANCZOS)
        det, rec = self.processors['ocrdet'], self.processors['ocr']
        with self.torch.inference_mode():
            inputs = det(images=view, return_tensors='pt')
            pred = self.models['ocrdet'](pixel_values=inputs['pixel_values'])
            data = det.post_process_object_detection(pred, target_sizes=self.torch.tensor([view.size[::-1]]))[0]
            crops = []
            for raw in data['boxes']:
                poly = raw.cpu().numpy().reshape(-1, 2)
                left, top = np.floor(poly.min(axis=0)).astype(int)
                right, bottom = np.ceil(poly.max(axis=0)).astype(int)
                box = (max(0,left), max(0,top), min(view.width,right+1), min(view.height,bottom+1))
                if box[2] > box[0] and box[3] > box[1]:
                    crops.append(tuple(map(int,box)))
            crops = sorted(crops, key=lambda b: -(b[2]-b[0])*(b[3]-b[1]))[:8]
            if not crops:
                return []
            rows = []
            for box in sorted(crops, key=lambda b: (b[1],b[0])):
                chunk = view.crop(box)
                inputs = rec(images=[chunk], return_tensors='pt')
                out = self.models['ocr'](pixel_values=inputs['pixel_values'])
                word = rec.post_process_text_recognition(out)[0]
                if word['text'].strip():
                    rows.append(dict(text=word['text'][:128],confidence=round(float(word['score']), 4),
                                     box=[round(v*d/s) for v,d,s in zip(box,image.size*2,view.size*2)]))
            return rows


def wordmark_score(visual, words, name):
    """Discount weak transcriptions and keep the visual ordering when no text matches."""
    match = name_match(words, name)
    return visual + .70 * match * (1 - visual) if match >= .65 else visual
