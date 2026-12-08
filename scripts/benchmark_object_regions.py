"""Measure synthetic object retrieval and box coverage for the lab's CPU baselines."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ml.datasets.fixtures import SHAPES, mark
from ml.retrieval.vision import DinoEncoder, WEIGHTS_SHA, model_canvas, propose_regions


RESNET_SHA = '1cf00ee468998c23d084361b02cffadabacb5074105564c596b8079f77ecb126'
SCENARIOS = ('separated', 'small', 'rotated', 'overlap', 'overlap_mono', 'dark', 'textured', 'low_contrast')
PROPOSALS = ('white-threshold', 'border-contrast', 'border-color', 'border-hybrid')
COLORS = ((36, 81, 152), (139, 49, 67), (23, 113, 90), (163, 98, 38), (97, 72, 139), (53, 64, 82))
LIGHT = ((128, 194, 244), (246, 149, 151), (135, 220, 166), (249, 191, 117), (198, 172, 251), (207, 220, 246))


class ResnetEncoder:
    def __init__(self, path):
        with (path / 'model.safetensors').open('rb') as weights:
            if file_digest(weights, 'sha256').hexdigest() != RESNET_SHA:
                raise ValueError('ResNet-18 checkpoint SHA-256 mismatch.')
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                               trust_remote_code=False).to('cpu').eval()

    def embed(self, images):
        with self.torch.inference_mode():
            inputs = self.processor(images=[model_canvas(image)[0] for image in images], return_tensors='pt')
            vectors = self.model(**inputs).pooler_output.flatten(1).float().cpu().numpy()
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def shape_mask(shape, extent, angle):
    mask = Image.new('L', (128, 128))
    offset = (128 - extent) // 2
    end = offset + extent - 1
    draw = ImageDraw.Draw(mask)
    if shape == 'ring':
        draw.ellipse((offset, offset, end, end), fill=255)
        inset = extent // 4
        draw.ellipse((offset + inset, offset + inset, end - inset, end - inset), fill=0)
    else:
        mark(draw, shape, (offset, offset, end + 1, end + 1), 255)
    rotated = mask.rotate(angle, resample=Image.Resampling.BICUBIC)
    return rotated.crop(rotated.point(lambda value: 255 if value >= 48 else 0).getbbox())


def compose(image, shape, extent, angle, center, color):
    mask = shape_mask(shape, extent, angle)
    x = center[0] - mask.width // 2
    y = center[1] - mask.height // 2
    image.paste(color, (x, y, x + mask.width, y + mask.height), mask)
    return x, y, x + mask.width, y + mask.height


def scene(kind, index):
    size = (256, 256)
    rng = np.random.default_rng(7820 + index)
    base = (31, 43, 53) if kind == 'dark' else (249, 247, 240)
    if kind == 'textured':
        noise = rng.normal(0, 7, size + (1,))
        pixels = np.clip(np.asarray(base) + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).line(((2, 253), (245, 18)), fill=(174, 177, 167), width=2)
    else:
        image = Image.new('RGB', size, base)
    centers = [(58, 67), (186, 69), (129, 185)]
    if kind in ('overlap', 'overlap_mono'):
        centers = [(91, 100), (132, 109), (164, 136)]
    labels = [(index + 2 * position) % len(SHAPES) for position in range(3)]
    boxes = []
    for position, (label, center) in enumerate(zip(labels, centers, strict=True)):
        x, y = (np.asarray(center) + rng.integers(-5, 6, size=2)).tolist()
        extent = 13 + 4 * position if kind == 'small' else 64 + 4 * position
        angle = (33 + 41 * position + 5 * index) if kind == 'rotated' else (position - 1) * 6
        palette = LIGHT if kind == 'dark' else COLORS
        color = palette[(label + index + position) % 6]
        if kind == 'overlap_mono':
            color = COLORS[0]
        elif kind == 'low_contrast':
            color = tuple(channel - 22 - 2 * position for channel in base)
        boxes.append(compose(image, SHAPES[label], extent, angle, (x, y), color))
    return image, boxes, labels


def iou(first, second):
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area_first + area_second - intersection)


def match_boxes(truth, proposals):
    edges = [[(index, score) for index, item in enumerate(proposals) if (score := iou(box, item)) >= .5]
             for box in truth]

    def candidates(target, used):
        if target == len(edges):
            yield (), 0.0
            return
        yield from candidates(target + 1, used)
        for proposal, score in edges[target]:
            if proposal not in used:
                for rest, total in candidates(target + 1, used | {proposal}):
                    yield ((target, proposal), *rest), total + score

    pairs, _ = max(candidates(0, set()), key=lambda item: (len(item[0]), item[1]))
    return pairs


def evaluate(encoder, gallery, scenes):
    gallery_vectors = encoder.embed(gallery)
    results = {}
    for kind, examples in scenes.items():
        timings = []
        counts = dict(top1=0, top3=0, objects=0, correct_by_shape=dict.fromkeys(SHAPES, 0))
        for image, boxes, labels in examples:
            begin = perf_counter()
            queries = encoder.embed([image.crop(box) for box in boxes])
            order = np.argsort(-(queries @ gallery_vectors.T), axis=1, kind='stable')
            timings.append((perf_counter() - begin) * 1000)
            for label, row in zip(labels, order, strict=True):
                correct = int(label == row[0])
                counts['top1'] += correct
                counts['top3'] += int(label in row[:3])
                counts['objects'] += 1
                counts['correct_by_shape'][SHAPES[label]] += correct
        counts['p95_ms_per_three'] = round(float(np.percentile(timings, 95)), 2)
        results[kind] = counts
    return gallery_vectors, results


def evaluate_proposals(encoder, gallery, scenes, method):
    results = {}
    for kind, examples in scenes.items():
        counts = dict(objects=0, proposals=0, matched=0, correct_after_proposal=0)
        for image, boxes, labels in examples:
            proposals = propose_regions(image, method=method)
            pairs = match_boxes(boxes, proposals)
            counts['objects'] += len(boxes)
            counts['proposals'] += len(proposals)
            counts['matched'] += len(pairs)
            if pairs:
                vectors = encoder.embed([image.crop(proposals[index]) for _, index in pairs])
                order = np.argmax(vectors @ gallery.T, axis=1)
                counts['correct_after_proposal'] += sum(int(labels[target] == guess)
                                                       for (target, _), guess in zip(pairs, order, strict=True))
        results[kind] = counts
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dinov2', type=Path)
    parser.add_argument('resnet', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    gallery = []
    for shape in SHAPES:
        image = Image.new('RGB', (128, 128), 'white')
        box = compose(image, shape, 96, 0, (64, 64), (42, 55, 66))
        gallery.append(image.crop(box))
    scenes = {kind: [scene(kind, index) for index in range(6)] for kind in SCENARIOS}
    dino = DinoEncoder(args.dinov2)
    dino_gallery, dino_stats = evaluate(dino, gallery, scenes)
    resnet = ResnetEncoder(args.resnet)
    _, resnet_stats = evaluate(resnet, gallery, scenes)

    proposal_stats = {method: evaluate_proposals(dino, dino_gallery, scenes, method) for method in PROPOSALS}
    blanks = {name: Image.new('RGB', (256, 256), color) for name, color in
              [('white', 'white'), ('dark', '#1f2b35'), ('pale', '#c8ccbe')]}
    null_counts = {name: {method: len(propose_regions(image, method=method)) for method in PROPOSALS}
                   for name, image in blanks.items()}
    unknowns = Image.new('RGB', (240, 240), 'white')
    pen = ImageDraw.Draw(unknowns)
    pen.rounded_rectangle((30, 25, 75, 180), radius=16, fill='#162e30')
    pen.line((104, 38, 188, 76, 148, 178, 214, 210), fill='#387d66', width=10)
    outsider = dino.embed([unknowns.crop((22, 20, 82, 186)), unknowns.crop((98, 30, 221, 217))]) @ dino_gallery.T
    open_set = [{'returned_label': SHAPES[int(np.argmax(scores))], 'cosine': round(float(max(scores)), 4)}
                for scores in outsider]
    report = {
        'truth': 'Original synthetic scenes. Closed-set nearest-prototype retrieval; no classifier was trained.',
        'scenes': len(SCENARIOS) * 6,
        'dino_sha256': WEIGHTS_SHA,
        'resnet_sha256': RESNET_SHA,
        'manual_roi': {'dinov2_small': dino_stats, 'resnet_18': resnet_stats},
        'proposal_iou_threshold': .5,
        'one_to_one_proposals': proposal_stats,
        'negative_blank_proposal_counts': null_counts,
        'unknown_inputs_still_get_matches': open_set,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for kind in SCENARIOS:
        matched = [proposal_stats[method][kind]['matched'] for method in PROPOSALS]
        print(f"{kind:12} DINO {dino_stats[kind]['top1']:2}/18 | ResNet {resnet_stats[kind]['top1']:2}/18 | "
              f'proposals {matched} / 18', flush=True)
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
