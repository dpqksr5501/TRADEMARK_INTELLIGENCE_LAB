"""Compare the actual PNG masks served by the lab with Open Images instance masks."""

import argparse
from base64 import b64decode
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from ml.detection.photo_detection import PhotoDetector
from scripts.benchmark_real_photos import load_photo
from scripts.prepare_openimages_eval import CLASSES


def overlap(left, right):
    union = np.count_nonzero(left | right)
    return np.count_nonzero(left & right) / union if union else 0.


def evaluate(truth, predictions):
    used = set()
    for label, pixels in predictions:
        best, index = max(((overlap(pixels, target), i) for i, (name, target) in enumerate(truth)
                           if i not in used and label == name), default=(0., -1))
        if best >= .5:
            used.add(index)
    return len(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    queries = {r['image_id']: r for r in json.loads(args.manifest.read_text(encoding='utf-8'))['query']}
    with (root / 'class-descriptions-boxable.csv').open(encoding='utf-8', newline='') as source:
        names = {key.replace('/', ''): name.lower() for key, name in csv.reader(source) if name in CLASSES}
    detector = PhotoDetector(args.model)
    assert detector.segmenter
    rows = []
    for shard in '0123':
        with ZipFile(root / f'test-masks-{shard}.zip') as archive:
            entries = defaultdict(list)
            for entry in archive.namelist():
                key, _, tail = Path(entry).name.partition('_')
                label = names.get(tail.rsplit('_', 1)[0])
                if key in queries and label:
                    entries[key].append((entry, label))
            for key, files in sorted(entries.items()):
                image = load_photo(root, queries[key])
                scale = min(1, 512 / max(image.size))
                grid = tuple(max(1, round(v * scale)) for v in image.size)
                truth = []
                for entry, label in files:
                    with archive.open(entry) as stream, Image.open(stream) as annotation:
                        truth.append((label, np.array(annotation.convert('L').resize(grid, Image.Resampling.NEAREST)) > 0))
                masks, rectangles = [], []
                for item in detector.objects(image, include_masks=True):
                    if item['mask_png']:
                        with Image.open(BytesIO(b64decode(item['mask_png']))) as mask:
                            mask_values = np.array(mask.resize(grid, Image.Resampling.NEAREST)) != 0
                        masks.append((item['label'], mask_values))
                    rectangle = Image.new('1', image.size)
                    x0, y0, x1, y1 = item['box']
                    ImageDraw.Draw(rectangle).rectangle((x0, y0, x1 - 1, y1 - 1), fill=1)
                    rectangles.append((item['label'], np.array(rectangle.resize(grid, Image.Resampling.NEAREST))))
                rows.append(dict(image_id=key, truth=len(truth), classes=dict(Counter(name for name, _ in truth)),
                                 mask_hits=evaluate(truth, masks), rectangle_hits=evaluate(truth, rectangles)))
    if not rows:
        raise ValueError('No annotated instances were found in the supplied mask archives.')
    report = dict(model=detector.version, shards='0123', photos=len(rows), max_grid_side=512,
                  metric='One-to-one correct class and visible-mask IoU >= 0.50 at score > 0.35',
                  source='https://storage.googleapis.com/openimages/web/download_v7.html', observations=rows)
    report.update({key: sum(row[key] for row in rows) for key in ('truth', 'mask_hits', 'rectangle_hits')})
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print({k: v for k, v in report.items() if k != 'observations'})


if __name__ == '__main__':
    main()
