"""Freeze a new photo cohort and independent Phosphor artwork for paired evaluation."""
import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

from PIL import Image
from scripts import prepare_openimages_eval as oi
from ml.retrieval.vision import pixel_hash

SEED = 'til-region-review-v2-blind'
PHOSPHOR = dict(triangle='fill/triangle-fill', ring='regular/circle', cross='bold/plus-bold',
                diamond='fill/diamond-fill', bars='bold/list-bold', star='fill/star-fill',
                fish='fill/fish-fill', heart='fill/heart-fill', bulb='fill/lightbulb-fill')
ART_SEED = 314179


def prepare_photos(root, output, exclude=None):
    previous = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    seen = previous['query'] + previous['gallery']
    if exclude:
        seen += json.loads(exclude.read_text(encoding='utf8'))
    ids = {r['image_id'] for r in seen}
    originals = {r['original'] for r in seen}
    pixels = {r['pixel_sha256'] for r in seen}
    seed = 'til-car-confirmation-v1' if exclude else SEED
    groups, attributes = oi.candidates(root, 'test', False, seed=seed)
    records = []
    for (label, size), choices in sorted(groups.items()):
        if exclude and label != 'Car':
            continue
        quota = 12 if exclude else (8 if label == 'Car' else 1)
        accepted = 0
        for row in choices:
            key = row['image_id']
            if key in ids or key not in attributes:
                continue
            attr = attributes[key]
            source = oi.license_identity(attr)
            if not source or source in originals:
                continue
            image, filename, url = oi.download_photo(root, 'test', key)
            digest = pixel_hash(image)
            width, height = image.size
            box = [round(v * dim) for v, dim in zip(row['normalized_box'], (width, height, width, height))]
            if digest in pixels or min(box[2]-box[0], box[3]-box[1]) < 8:
                continue
            records.append(dict(**row, box=box, file=filename, size=image.size, pixel_sha256=digest,
                                original=source, creator=attr['Author'], license=oi.CC_BY, download=url))
            ids.add(key)
            pixels.add(digest)
            originals.add(source)
            accepted += 1
            if accepted == quota:
                break
        if accepted != quota:
            raise RuntimeError(f'Insufficient new photos for {label}/{size}')
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf8')


def prepare_icons(archive, directory, browser):
    from playwright.sync_api import sync_playwright
    digest = sha256(archive.read_bytes()).hexdigest()
    if digest != '313332be6190b724da24107addd781799b48bf76b13963f24501112ffe1baadd':
        raise ValueError('Expected @phosphor-icons/core 2.1.1 package archive.')
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package, sync_playwright() as pw:
        chrome = pw.chromium.launch(executable_path=browser)
        page = chrome.new_page()
        for name, entry in PHOSPHOR.items():
            svg = package.extractfile('package/assets/' + entry + '.svg').read()
            png = page.evaluate("""async data => {
                const im = new Image();
                im.src = 'data:image/svg+xml;base64,' + data;
                await im.decode();
                const canvas = document.createElement('canvas');
                canvas.width = canvas.height = 160;
                canvas.getContext('2d').drawImage(im, 0, 0, 160, 160);
                return canvas.toDataURL().split(',')[1];
            }""", b64encode(svg).decode())
            mask = Image.open(BytesIO(b64decode(png))).getchannel('A')
            mask.crop(mask.getbbox()).save(directory / (name + '.png'))
        (directory / 'LICENSE').write_bytes(package.extractfile('package/LICENSE').read())
        (directory / 'source.sha256').write_text(digest)
        chrome.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['photos', 'icons'])
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--browser')
    parser.add_argument('--exclude', type=Path, help='First cohort to exclude for the independent car confirmation.')
    args = parser.parse_args()
    if args.kind == 'photos':
        prepare_photos(args.source.resolve(), args.output, args.exclude)
    else:
        prepare_icons(args.source, args.output, args.browser)
