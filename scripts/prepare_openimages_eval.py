"""Select and download a reproducible, licensed Open Images photo evaluation sample."""

import argparse
import csv
from hashlib import sha256
import heapq
import json
import re
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from ml.retrieval.vision import MAX_IMAGE_BYTES, decode_image, pixel_hash


CLASSES = ('Person', 'Car', 'Truck', 'Bus', 'Bicycle', 'Motorcycle')
BIN_LIMITS = (.05, .25)
SEED = 'til-openimages-photo-2026-12-03-v1'
IMAGE_ID = re.compile(r'[0-9a-f]{16}\Z')
CC_BY = 'https://creativecommons.org/licenses/by/2.0/'


def size_bin(area):
    return 'small' if area < BIN_LIMITS[0] else ('medium' if area < BIN_LIMITS[1] else 'large')


def candidates(directory, split, gallery, *, seed=SEED):
    with (directory / 'class-descriptions-boxable.csv').open(encoding='utf-8', newline='') as source:
        classes = {key: name for key, name in csv.reader(source) if name in CLASSES}
    if set(classes.values()) != set(CLASSES):
        raise ValueError('The annotation classes differ from the intended sample.')

    groups = {label: {} for label in CLASSES}
    with (directory / f'{split}-annotations-bbox.csv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            label = classes.get(row['LabelName'])
            image_id = row['ImageID']
            if (not label or not IMAGE_ID.fullmatch(image_id) or row['Confidence'] != '1'
                    or row['IsGroupOf'] != '0' or row['IsDepiction'] != '0'):
                continue
            box = [float(row[key]) for key in ('XMin', 'YMin', 'XMax', 'YMax')]
            x0, y0, x1, y1 = box
            area = (x1 - x0) * (y1 - y0)
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or area < .006:
                continue
            occluded, truncated = row['IsOccluded'] == '1', row['IsTruncated'] == '1'
            if gallery and (area < .075 or occluded or truncated):
                continue
            category = 'gallery' if gallery else size_bin(area)
            per_image = groups[label].setdefault(category, {})
            if image_id not in per_image or area > per_image[image_id]['area']:
                per_image[image_id] = dict(image_id=image_id, label=label, normalized_box=box, area=area,
                                           size_bin=size_bin(area), occluded=occluded, truncated=truncated)

    selected = {}
    for label, bins in groups.items():
        for category, images in bins.items():
            def key(item):
                return sha256(f'{seed}:{split}:{label}:{category}:{item["image_id"]}'.encode()).digest()

            selected[label, category] = heapq.nsmallest(160, images.values(), key=key)
    ids = {item['image_id'] for rows in selected.values() for item in rows}
    with (directory / f'{split}-images-with-rotation.csv').open(encoding='utf-8', newline='') as source:
        info = {row['ImageID']: row for row in csv.DictReader(source) if row['ImageID'] in ids}
    return selected, info


def license_identity(row):
    license_info = urlsplit(row['License'])
    if (license_info.hostname != 'creativecommons.org' or license_info.path.rstrip('/') != '/licenses/by/2.0'
            or row['Rotation'] not in ('0', '0.0') or not row['Author'] or not row['OriginalLandingURL']):
        return None
    return row['OriginalLandingURL'].rstrip('/')


def download_photo(directory, split, image_id):
    storage = f'https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg'
    relative = Path('images') / split / (image_id + '.jpg')
    path = directory / relative
    if path.exists():
        with path.open('rb') as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
    else:
        with urlopen(storage, timeout=15) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
    image = decode_image(data)
    if not path.exists():
        path.write_bytes(data)
    return image, relative.as_posix(), storage


def pick(directory, split, gallery, used, failures):
    selected, info = candidates(directory, split, gallery)
    (directory / 'images' / split).mkdir(parents=True, exist_ok=True)
    rows = []
    for label in CLASSES:
        for category in (('gallery',) if gallery else ('small', 'medium', 'large')):
            accepted = 0
            for record in selected.get((label, category), []):
                image_id = record['image_id']
                if image_id not in info or image_id in used['id']:
                    continue
                row = info[image_id]
                reference = license_identity(row)
                if reference is None or reference in used['original']:
                    continue
                try:
                    image, filename, storage = download_photo(directory, split, image_id)
                except (OSError, ValueError, URLError) as error:
                    failures.append({'id': image_id, 'split': split, 'reason': type(error).__name__})
                    continue
                checksum = pixel_hash(image)
                if checksum in used['pixels']:
                    continue
                width, height = image.size
                box = [round(value * scale) for value, scale in zip(record['normalized_box'],
                       (width, height, width, height), strict=True)]
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                rows.append({**record, 'box': box, 'size': [width, height], 'pixel_sha256': checksum, 'file': filename,
                             'split': split, 'creator': row['Author'], 'title': row['Title'], 'original': reference,
                             'creator_url': row['AuthorProfileURL'], 'license': CC_BY, 'download': storage})
                used['id'].add(image_id)
                used['original'].add(reference)
                used['pixels'].add(checksum)
                accepted += 1
                if accepted == 8:
                    break
            if accepted != 8:
                raise RuntimeError(f'Insufficient licensed images for {split} / {label} / {category}: {accepted}.')
            print(f'Selected {split} / {label} / {category}: {accepted}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    used = {'id': set(), 'original': set(), 'pixels': set()}
    failures = []
    gallery = pick(args.metadata, 'validation', True, used, failures)
    query = pick(args.metadata, 'test', False, used, failures)
    manifest = {'dataset': 'Open Images V7 download links for V5 bounding boxes', 'seed': SEED,
                'gallery': gallery, 'query': query, 'fetch_failures': failures}
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{len(gallery)} reference images and {len(query)} held-out photos; {len(failures)} failed fetches.', flush=True)


if __name__ == '__main__':
    main()
