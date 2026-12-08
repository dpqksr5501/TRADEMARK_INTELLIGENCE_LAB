"""Time one pinned CPU detector in a fresh process on the frozen Open Images cohort."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from collections import Counter

import numpy as np

from ml.detection.photo_detection import DETECTOR_SCORE, MAX_BOXES, SCENE_LIMIT, PhotoDetector
from scripts.benchmark_real_photos import IOU_THRESHOLD, load_photo
from scripts.benchmark_object_regions import iou
from scripts.prepare_openimages_eval import CLASSES


def scene_annotations(root, queries, excluded=None):
    sizes = {row['image_id']: row['size'] for row in queries}
    annotations = {image_id: [] for image_id in sizes}
    with (root / 'class-descriptions-boxable.csv').open(encoding='utf-8', newline='') as stream:
        labels = {code: name.lower() for code, name in csv.reader(stream) if name in CLASSES}
    with (root / 'test-annotations-bbox.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key, label = row['ImageID'], labels.get(row['LabelName'])
            if key not in sizes or not label or row['Confidence'] != '1':
                continue
            if row['IsGroupOf'] != '0' or row['IsDepiction'] != '0':
                if excluded is not None:
                    excluded[key].add(label)
                continue
            width, height = sizes[key]
            box = tuple(round(float(row[field]) * scale) for field, scale in
                        zip(('XMin', 'YMin', 'XMax', 'YMax'), (width, height, width, height), strict=True))
            if box[0] < box[2] and box[1] < box[3] and (label, box) not in annotations[key]:
                annotations[key].append((label, box))
    return annotations


def score_scene(truth, objects):
    # Confidence-ordered, same-class, one-to-one matching. Each prediction can credit one instance.
    found = set()
    for box, label, _ in objects:
        overlap, index = max(((iou(box, target), i) for i, (name, target) in enumerate(truth)
                              if name == label and i not in found), default=(0, -1))
        if overlap >= IOU_THRESHOLD:
            found.add(index)
    pairs = [(i, j) for i, j in combinations(range(len(truth)), 2) if iou(truth[i][1], truth[j][1]) >= .10]
    return {'objects': len(truth), 'matched': len(found), 'overlap_pairs': len(pairs),
            'both_matched': sum(i in found and j in found for i, j in pairs),
            'same_class_pairs': sum(truth[i][0] == truth[j][0] for i, j in pairs),
            'same_class_both': sum(truth[i][0] == truth[j][0] and i in found and j in found for i, j in pairs)}


def scene_summary(rows):
    return {'scenes': len(rows), 'all_matched': sum(row['matched'] == row['objects'] for row in rows),
            **{key: sum(row[key] for row in rows) for key in
               ('objects', 'matched', 'overlap_pairs', 'both_matched', 'same_class_pairs', 'same_class_both')}}


def audit(truth, objects, excluded):
    # Other classes may lack annotations in this image. Count extras only in eligible image/class pairs.
    eligible = {label for label, _ in truth} - excluded
    targets = [(label, box) for label, box in truth if label in eligible]
    used = set()
    totals = Counter(targets=len(targets))
    for box, label, _ in objects:
        if label not in eligible:
            continue
        overlaps = [(iou(box, target), i) for i, (name, target) in enumerate(targets) if name == label]
        score, index = max((pair for pair in overlaps if pair[1] not in used), default=(0, -1))
        if score >= IOU_THRESHOLD:
            used.add(index)
            totals['matched'] += 1
        elif any(value >= IOU_THRESHOLD for value, _ in overlaps):
            totals['duplicate'] += 1
        elif score >= .1:
            totals['loose_box'] += 1
        else:
            totals['other_unmatched'] += 1
    totals['missed'] = len(targets) - len(used)
    return totals


def summarize(rows):
    return {'photos': len(rows), 'located': sum(r['located'] for r in rows),
            'class_and_box': sum(r['class_and_box'] for r in rows),
            'first_class_and_box': sum(r['first_class_and_box'] for r in rows),
            'p50_ms': round(float(np.median([r['ms'] for r in rows])), 2),
            'p95_ms': round(float(np.percentile([r['ms'] for r in rows], 95)), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--high-detail', action='store_true', help='Evaluate the same Small weights at 640 pixels.')
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    excluded = {row['image_id']: set() for row in manifest['query']}
    truth = scene_annotations(root, manifest['query'], excluded)
    audits = {threshold: Counter() for threshold in (.20, DETECTOR_SCORE)}
    review_scenes = []
    warmup = load_photo(root, manifest['gallery'][0])
    start = perf_counter()
    detector = PhotoDetector(args.model_dir)
    detector.boxes(warmup, high_detail=args.high_detail)
    cold_ms = round((perf_counter() - start) * 1000, 2)
    rows = []
    for row in manifest['query']:
        image = load_photo(root, row)
        start = perf_counter()
        candidates = detector.boxes(image, SCENE_LIMIT, threshold=.20, high_detail=args.high_detail)
        elapsed_ms = round((perf_counter() - start) * 1000, 2)
        objects = [obj for obj in candidates if obj[2] > DETECTOR_SCORE]
        annotated = truth[row['image_id']]
        for threshold, totals in audits.items():
            totals.update(audit(annotated, [obj for obj in candidates if obj[2] > threshold], excluded[row['image_id']]))
        if len(annotated) >= 2:
            review_scenes.append(score_scene(annotated, candidates))
        shortlist = objects[:MAX_BOXES]
        overlaps = [iou(row['box'], box) >= IOU_THRESHOLD for box, _, _ in shortlist]
        aligned = [overlap and label == row['label'].lower()
                   for overlap, (_, label, _) in zip(overlaps, shortlist, strict=True)]
        rows.append({'image_id': row['image_id'], 'label': row['label'], 'size': row['size_bin'],
                     'located': any(overlaps), 'class_and_box': any(aligned),
                     'first_class_and_box': bool(aligned and aligned[0]), 'ms': elapsed_ms,
                     'predictions': len(objects), 'top12_scene': score_scene(truth[row['image_id']], shortlist),
                     **score_scene(truth[row['image_id']], objects)})
    report = {'model': detector.version + ('@640' if args.high_detail else ''), 'seed': manifest['seed'], 'score_threshold': DETECTOR_SCORE,
              'max_boxes': MAX_BOXES, 'iou_threshold': IOU_THRESHOLD, 'first_load_and_box_ms': cold_ms,
              'total': summarize(rows),
              'scene_box_limit': SCENE_LIMIT, 'overlap_pair_min_iou': .10,
              'multi_object_top12': scene_summary([r['top12_scene'] for r in rows if r['objects'] >= 2]),
              'multi_object': scene_summary([r for r in rows if r['objects'] >= 2]),
              'crowded': scene_summary([r for r in rows if r['objects'] >= 5]),
              'overlapping': scene_summary([r for r in rows if r['overlap_pairs']]),
              'by_class': {label: summarize([r for r in rows if r['label'] == label])
                           for label in sorted({r['label'] for r in rows})},
              'by_size': {size: summarize([r for r in rows if r['size'] == size])
                          for size in ('small', 'medium', 'large')}, 'observations': rows}
    report['review_threshold'] = .20
    report['multi_object_review'] = scene_summary(review_scenes)
    report['annotated_class_audit'] = audits
    report['timing_scope'] = 'CPU inference plus box decoding at 0.20, no mask encoding or HTTP'
    import psutil
    report['peak_working_set_mib'] = round(getattr(psutil.Process().memory_info(), 'peak_wset',
                                                  psutil.Process().memory_info().rss) / 2**20, 1)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(report['model'], report['total'], flush=True)


if __name__ == '__main__':
    main()
