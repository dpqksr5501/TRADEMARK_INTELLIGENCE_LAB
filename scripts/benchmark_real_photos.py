"""Compare real-photo retrieval, box coverage, and CNN-backed detection on CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ml.detection.photo_detection import DETECTOR_SCORE, MAX_BOXES, RTDETR_SHA, PhotoDetector
from ml.retrieval.vision import DinoEncoder, PROPOSAL_METHOD, WEIGHTS_SHA, decode_image, pixel_hash, propose_regions
from scripts.benchmark_object_regions import RESNET_SHA, ResnetEncoder, iou
from scripts.prepare_openimages_eval import CLASSES, CC_BY


IOU_THRESHOLD = .5


def load_photo(root, row):
    path = (root / row['file']).resolve(strict=True)
    if not path.is_relative_to(root) or row['license'] != CC_BY:
        raise ValueError('Photo is outside the approved local set or lacks matching license metadata.')
    image = decode_image(path.read_bytes())
    if list(image.size) != row['size'] or pixel_hash(image) != row['pixel_sha256']:
        raise ValueError(f'Photo fingerprint or orientation changed: {row["image_id"]}')
    return image


def vectors(encoder, images):
    return np.concatenate([encoder.embed(images[index:index + 8]) for index in range(0, len(images), 8)])


def match(vector, gallery, labels, target):
    ranking = np.argsort(-(gallery @ vector), kind='stable')
    top = [labels[index] for index in ranking[:5]]
    return {'top1': top[0], 'hit1': top[0] == target, 'hit5': target in top,
            'score': round(float(gallery[ranking[0]] @ vector), 4)}


def duration_ms(start):
    return round((perf_counter() - start) * 1000, 3)


def evaluate_one(row, image, models, gallery, gallery_labels, detector):
    truth, label = row['box'], row['label']
    answer = {key: row[key] for key in ('image_id', 'label', 'size_bin', 'occluded', 'truncated')}
    answer['retrieval'] = {}
    for name, model in models.items():
        start = perf_counter()
        whole, region = model.embed([image, image.crop(truth)])
        answer['retrieval'][name] = {
            'whole': match(whole, gallery[name]['whole'], gallery_labels, label),
            'manual': match(region, gallery[name]['manual'], gallery_labels, label),
            'ms_for_whole_and_roi': duration_ms(start),
        }

    start = perf_counter()
    proposals = propose_regions(image)
    heuristic_ms = duration_ms(start)
    max_iou, best = max(((iou(truth, box), box) for box in proposals), default=(0.0, None), key=lambda item: item[0])
    best_label = None
    if max_iou >= IOU_THRESHOLD:
        found, = models['dinov2_small'].embed([image.crop(best)])
        best_label = match(found, gallery['dinov2_small']['manual'], gallery_labels, label)['top1']
    answer['heuristic'] = {'coverage': max_iou >= IOU_THRESHOLD, 'best_iou': round(max_iou, 4), 'count': len(proposals),
                           'ms': heuristic_ms, 'category_after_best_box': best_label, 'best_box': best}

    start = perf_counter()
    detected = detector.boxes(image)
    detector_ms = duration_ms(start)
    best_detector_iou, best_detector_box = max(((iou(truth, box), box) for box, _, _ in detected),
                                              default=(0.0, None), key=lambda item: item[0])
    label_iou = max((iou(truth, box) for box, predicted, _ in detected if predicted == label.lower()), default=0.0)
    detected_retrieval = None
    if best_detector_iou >= IOU_THRESHOLD:
        found, = models['dinov2_small'].embed([image.crop(best_detector_box)])
        detected_retrieval = match(found, gallery['dinov2_small']['manual'], gallery_labels, label)['top1']
    answer['rtdetr'] = {'coverage': best_detector_iou >= IOU_THRESHOLD, 'category_detected': label_iou >= IOU_THRESHOLD,
                        'best_iou': round(best_detector_iou, 4), 'best_matching_category_iou': round(label_iou, 4),
                        'count': len(detected), 'ms': detector_ms, 'category_after_best_box': detected_retrieval,
                        'best_box': best_detector_box}
    return answer


def summarize(rows):
    result = {'photos': len(rows)}
    for model in ('dinov2_small', 'resnet_18'):
        model_rows = [row['retrieval'][model] for row in rows]
        result[model] = {f'{mode}_{metric}': sum(row[mode][metric] for row in model_rows)
                         for mode in ('whole', 'manual') for metric in ('hit1', 'hit5')}
        result[model]['p95_ms_for_whole_and_roi'] = round(float(np.percentile(
            [row['ms_for_whole_and_roi'] for row in model_rows], 95)), 2)
    for method in ('heuristic', 'rtdetr'):
        values = [row[method] for row in rows]
        result[method] = {'covered': sum(item['coverage'] for item in values),
                          'p50_ms': round(float(np.median([item['ms'] for item in values])), 2),
                          'p95_ms': round(float(np.percentile([item['ms'] for item in values], 95)), 2),
                          'mean_proposals': round(sum(item['count'] for item in values) / len(values), 2),
                          'retrieval_after_best_box': sum(row[method]['category_after_best_box'] == row['label'] for row in rows)}
    result['rtdetr']['correct_box_and_category'] = sum(row['rtdetr']['category_detected'] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('dinov2', type=Path)
    parser.add_argument('resnet', type=Path)
    parser.add_argument('rtdetr', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    references, queries = manifest['gallery'], manifest['query']
    for field in ('image_id', 'pixel_sha256', 'original'):
        assert len({row[field] for row in references + queries}) == len(references) + len(queries), field
    assert len(references) == 48 and len(queries) == 144
    labels = [row['label'] for row in references]
    images = [load_photo(root, row) for row in references]
    regions = [image.crop(row['box']) for image, row in zip(images, references, strict=True)]

    dino = DinoEncoder(args.dinov2)
    dino_features = {'whole': vectors(dino, images), 'manual': vectors(dino, regions)}
    resnet = ResnetEncoder(args.resnet)
    resnet_features = {'whole': vectors(resnet, images), 'manual': vectors(resnet, regions)}
    detector = PhotoDetector(args.rtdetr)
    detector.boxes(images[0])
    models = {'dinov2_small': dino, 'resnet_18': resnet}
    gallery = {'dinov2_small': dino_features, 'resnet_18': resnet_features}
    observations = []
    for number, row in enumerate(queries, 1):
        observations.append(evaluate_one(row, load_photo(root, row), models, gallery, labels, detector))
        if number % 24 == 0:
            print(f'Evaluated {number}/{len(queries)} photos', flush=True)

    report = {
        'dataset': manifest['dataset'], 'gallery_photos': len(references), 'query_photos': len(queries),
        'seed': manifest['seed'], 'photo_selection': '48 validation gallery photos; 144 held-out test photos.',
        'iou_threshold': IOU_THRESHOLD, 'detection_score_threshold': DETECTOR_SCORE, 'max_boxes': MAX_BOXES,
        'heuristic_method': PROPOSAL_METHOD,
        'model_sha256': {'dinov2': WEIGHTS_SHA, 'resnet': RESNET_SHA, 'rtdetr': RTDETR_SHA},
        'overall': summarize(observations),
        'per_category': {label: summarize([row for row in observations if row['label'] == label]) for label in CLASSES},
        'by_size': {size: summarize([row for row in observations if row['size_bin'] == size])
                    for size in ('small', 'medium', 'large')},
        'notes': 'One target box per image. Best-box retrieval gives an oracle the target location to select the proposal.',
        'observations': observations,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['overall'], indent=2), flush=True)


if __name__ == '__main__':
    main()
