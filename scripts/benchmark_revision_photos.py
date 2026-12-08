"""Compare the old and contextual car ROI against the same frozen DINOv2 gallery."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ml.detection.photo_detection import PhotoDetector, SCENE_LIMIT
from ml.retrieval.vision import DinoEncoder, car_search_box
from scripts.benchmark_object_regions import iou
from scripts.benchmark_real_photos import load_photo
from scripts.compare_photo_detectors import scene_annotations
from scripts.report_revision_eval import retrieval


def rankings(vectors, gallery, labels, target):
    result = []
    for scores in vectors @ gallery.T:
        order = np.argsort(-scores, kind='stable')
        rank = next(i for i, index in enumerate(order, 1) if labels[index] == target)
        result.append({'rank': rank, 'top': labels[order[0]], 'score': float(scores[order[0]])})
    return result


def evaluate(args):
    manifest = json.loads((args.root/'manifest.json').read_text(encoding='utf8'))
    queries = (json.loads(args.fresh.read_text(encoding='utf8')) if args.fresh else
               [r for r in manifest['query'] if r['label']=='Car'])
    gallery = manifest['gallery']
    encoder = DinoEncoder(args.models/'dinov2-small')
    detector = PhotoDetector(args.models/'rf-detr-small')
    features = []
    for i in range(0, len(gallery), 2):
        features.extend(encoder.embed([load_photo(args.root, r).crop(r['box']) for r in gallery[i:i+2]]))
    labels = [r['label'] for r in gallery]
    features = np.asarray(features)
    truth = scene_annotations(args.root, queries)
    out = []
    for row in queries:
        image = load_photo(args.root, row)
        tick = perf_counter()
        objects = detector.boxes(image, limit=SCENE_LIMIT)
        detection_ms = (perf_counter()-tick)*1000
        label = row['label']
        overlap, box = max(((iou(b, row['box']), b) for b,c,_ in objects if c == label.lower()),
                           default=(0, None))
        record = dict(id=row['image_id'], label=label, size=row['size_bin'], truth=truth[row['image_id']],
                      objects=[dict(box=list(b), label=c, score=s) for b,c,s in objects],
                      selected_iou=round(overlap, 4), detector_ms=round(detection_ms, 2))
        if overlap >= .5:
            areas = [list(box), list(car_search_box(box, image.size)) if label == 'Car' else list(box)]
            tick = perf_counter()
            vectors = encoder.embed([image.crop(b) for b in areas])
            record.update(search=rankings(vectors, features, labels, label), boxes=areas,
                          comparison_ms=round((perf_counter()-tick)*1000, 2))
        out.append(record)
    metrics = retrieval(out)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf8')
    for label, values in metrics.items():
        print(label, 'queries', values['queries'], 'located', values['located'],
              'top-1 before/after', values['hit1'], 'context retries', values['retries'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=lambda value: Path(value).resolve())
    parser.add_argument('models', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fresh', type=Path)
    evaluate(parser.parse_args())
