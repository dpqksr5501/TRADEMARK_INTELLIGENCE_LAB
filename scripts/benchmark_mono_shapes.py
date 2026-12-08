"""Compare local geometry fitting and embedding-based proposals on pinned icon sets."""

import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import tarfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from ml.datasets.fixtures import SHAPES
from scripts import benchmark_object_regions as old

PACKAGE_SHA = '5ec2a52a7de279ac2f26d193dd5748343ec00ba613413bd5ab9202b36d06a8e2'
ICONS = dict(triangle='triangle-fill', ring='circle', cross='plus-lg', diamond='diamond-fill',
             bars='list', star='star-fill', heart='heart-fill', cloud='cloud-fill', lightning='lightning-fill')
SEED = 591203
TABLER_SHA = 'ff1057024d11d9eb36e2292433aa4c1488a7c29f2378dd42d8a0be2623cc3819'
TABLER = dict(triangle='filled/triangle', ring='outline/circle', cross='outline/plus', diamond='filled/square-rotated',
              bars='outline/menu-2', star='filled/star', apple='filled/apple', fish='outline/fish', bulb='filled/bulb')


def prepare_icons(archive, directory, executable):
    from playwright.sync_api import sync_playwright
    digest = sha256(archive.read_bytes()).hexdigest()
    if digest not in (PACKAGE_SHA, TABLER_SHA):
        raise ValueError('Expected one of the pinned official icon archives.')
    icons = ICONS if digest == PACKAGE_SHA else TABLER
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package, sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(executable), args=['--disable-background-networking'])
        page = browser.new_page()
        for name, icon in icons.items():
            svg = package.extractfile('package/icons/' + icon + '.svg').read()
            encoded = page.evaluate("""async data => {
                const img = new Image();
                img.src = 'data:image/svg+xml;base64,' + data;
                await img.decode();
                const canvas = document.createElement('canvas');
                canvas.width = canvas.height = 160;
                canvas.getContext('2d').drawImage(img, 0, 0, 160, 160);
                return canvas.toDataURL().split(',')[1];
            }""", b64encode(svg).decode())
            mask = Image.open(BytesIO(b64decode(encoded))).getchannel('A')
            mask.crop(mask.getbbox()).save(directory / (name + '.png'))
        (directory / 'LICENSE').write_bytes(package.extractfile('package/LICENSE').read())
        (directory / 'source.sha256').write_text(digest)
        browser.close()


def instance(label, local, box, size):
    mask = Image.new('L', size)
    mask.paste(local, box[:2])
    return label, box, mask


def originals():
    compose = old.compose
    for i in range(6):
        truth = []
        def record(image, shape, extent, angle, center, color):
            box = compose(image, shape, extent, angle, center, color)
            truth.append(instance(shape, old.shape_mask(shape, extent, angle), box, image.size))
            return box
        with patch.object(old, 'compose', record):
            image, _, _ = old.scene('overlap_mono', i)
        yield f'original-{i}', image, truth


def independent(directory, glyphs, seed, *, mixed=False):
    rng = np.random.default_rng(seed)
    icons = {name: Image.open(directory / (name + '.png')).copy() for name in glyphs}
    for i in range(12 if mixed else 36):
        count = 2 + i % 3
        labels = [SHAPES[(i // 3 + j * 2 + i % 3) % 6] for j in range(count)]
        if i % 4 == 0:
            labels[1] = labels[0]
        if mixed:
            labels[-1] = list(glyphs)[6+i%3]
        angle = rng.uniform(0, 2 * math.pi)
        size = (256, 224)
        background, ink = ('#25303d', '#d9b375') if i % 4 == 1 else ('#f8f6f0', '#254449')
        image = Image.new('RGB', size, background)
        truth = []
        for j, name in enumerate(labels):
            width = int(rng.integers(53, 86))
            height = round(width * rng.uniform(.78, 1.18) * icons[name].height / icons[name].width)
            local = icons[name].resize((width, height), Image.Resampling.LANCZOS)
            local = local.rotate(float(rng.uniform(-32, 32)), Image.Resampling.BICUBIC, expand=True)
            local = local.crop(local.point(lambda p: 255 if p >= 128 else 0).getbbox())
            theta = angle + 2 * math.pi * j / count
            radius = rng.uniform(17, 30)
            x = round(128 + radius * math.cos(theta) - local.width / 2)
            y = round(112 + radius * math.sin(theta) - local.height / 2)
            box = (x, y, x + local.width, y + local.height)
            image.paste(ink, box, local)
            if name in SHAPES:
                truth.append(instance(name, local, box, size))
        yield f'{"mixed" if mixed else "layout"}-{i:02}', image, truth


def negatives(directory, glyphs):
    for name in list(glyphs)[6:]:
        for angle in (0, 23, 71):
            glyph = Image.open(directory / (name + '.png'))
            local = glyph.resize((90, 76)).rotate(angle, Image.Resampling.BICUBIC, expand=True)
            image = Image.new('RGB', (224, 200), 'white')
            image.paste('#243341', (48, 44), local)
            yield f'unknown-{name}-{angle}', image, []
    yield 'blank', Image.new('RGB', (224, 200), 'white'), []


def baseline(encoder, gallery, image):
    boxes = old.propose_regions(image)
    output = []
    for start in range(0, len(boxes), 3):
        group = boxes[start:start + 3]
        vectors = encoder.embed([image.crop(box) for box in group])
        for box, scores in zip(group, vectors @ gallery.T, strict=True):
            output.append(dict(label=SHAPES[int(scores.argmax())], box=box))
    return output


def hits(truth, items, mode):
    # Maximum-cardinality one-to-one assignment at the same IoU threshold for both methods.
    edges = []
    for name, box, mask in truth:
        matching = []
        for i, item in enumerate(items):
            if item['label'] != name:
                continue
            similarity = old.iou(box, item['box'])
            if mode == 'mask':
                predicted = Image.new('1', mask.size)
                x, y, right, bottom = item['box']
                glyph = item['silhouette'].resize((right - x, bottom - y), Image.Resampling.NEAREST)
                predicted.paste(glyph.convert('1'), (x, y))
                a, b = np.asarray(predicted), np.asarray(mask) >= 128
                similarity = np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))
            if similarity >= .5:
                matching.append((similarity, i))
        edges.append(sorted(matching, reverse=True))
    owners = {}
    def assign(j, visited):
        for _, i in edges[j]:
            if i not in visited:
                visited.add(i)
                if i not in owners or assign(owners[i], visited):
                    owners[i] = j
                    return True
        return False
    return sum(assign(j, set()) for j in range(len(edges)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('icons', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--browser', type=Path)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--by-shape', action='store_true', help='Report per-class errors for the CPU fitter alone.')
    args = parser.parse_args()
    if args.archive:
        if not args.browser:
            parser.error('--archive requires --browser with the local Chromium executable.')
        prepare_icons(args.archive, args.icons, args.browser)
        return
    if not args.output or (not args.by_shape and not args.encoder):
        parser.error('Provide --output and either --encoder or --by-shape.')
    import psutil
    from ml.detection.mono_shapes import fit_shapes
    from ml.retrieval.vision import DinoEncoder
    digest = (args.icons / 'source.sha256').read_text()
    if digest not in (TABLER_SHA, PACKAGE_SHA):
        parser.error('The icon set does not match a pinned evaluation package.')
    glyphs, seed = (TABLER, 74029) if digest == TABLER_SHA else (ICONS, SEED)
    groups = {'existing': list(originals()), 'independent': list(independent(args.icons, glyphs, seed)),
              'mixed': list(independent(args.icons, glyphs, seed+1, mixed=True)),
              'negative': list(negatives(args.icons, glyphs))}
    if args.by_shape:
        breakdown = {}
        for group, scenes in groups.items():
            totals = {name: dict(objects=0, proposed=0, named_boxes=0, named_masks=0) for name in SHAPES}
            for _, image, truth in scenes:
                result = fit_shapes(image)
                for name, row in totals.items():
                    actual = [target for target in truth if target[0] == name]
                    predicted = [item for item in result if item['label'] == name]
                    row['objects'] += len(actual)
                    row['proposed'] += len(predicted)
                    row['named_boxes'] += hits(actual, predicted, 'box')
                    row['named_masks'] += hits(actual, predicted, 'mask')
            breakdown[group] = totals
        args.output.write_text(json.dumps({'seed': seed, 'package_sha256': digest, 'by_shape': breakdown},
                                          indent=2) + '\n', encoding='utf-8')
        return
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    rows = []
    # Record the local fitter before importing torch or loading the comparison encoder.
    for group, scenes in groups.items():
        for key, image, truth in scenes:
            start = perf_counter()
            result = fit_shapes(image)
            elapsed = (perf_counter() - start) * 1000
            rows.append(dict(group=group, id=key, objects=len(truth), proposed=len(result),
                             named_boxes=hits(truth, result, 'box'), named_masks=hits(truth, result, 'mask'),
                             ms=round(elapsed, 2), source_pixels=sha256(image.tobytes()).hexdigest()))
    memory = proc.memory_info()
    peak = getattr(memory, 'peak_wset', None)
    encoder = DinoEncoder(args.encoder)
    refs = []
    for label in SHAPES:
        canvas = Image.new('RGB', (128, 128), 'white')
        box = old.compose(canvas, label, 96, 0, (64, 64), (42, 55, 66))
        refs.append(canvas.crop(box))
    gallery = encoder.embed(refs)
    for row, (_, image, truth) in zip(rows, (s for scenes in groups.values() for s in scenes), strict=True):
        begin = perf_counter()
        result = baseline(encoder, gallery, image)
        row.update(baseline_ms=round((perf_counter() - begin) * 1000, 2),
                   baseline_proposed=len(result), baseline_hits=hits(truth, result, 'box'))
    summary = {}
    for group in groups:
        subset = [row for row in rows if row['group'] == group]
        keys = ('objects','proposed','named_boxes','named_masks','baseline_proposed','baseline_hits')
        summary[group] = {k:sum(r[k] for r in subset) for k in keys}
        summary[group].update(images=len(subset), complete=sum(r['named_boxes']==r['objects'] and
            r['proposed']==r['objects'] for r in subset), p95_ms=round(float(np.percentile([r['ms'] for r in subset],95)),1),
            baseline_p95_ms=round(float(np.percentile([r['baseline_ms'] for r in subset],95)),1))
    report = dict(seed=seed, package_sha256=digest, threshold=.5, summary=summary, observations=rows,
                  fitter_rss_before_mib=round(rss_before/2**20,1), fitter_rss_after_mib=round(memory.rss/2**20,1),
                  fitter_process_peak_mib=round(peak/2**20,1) if peak else None)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='observations'}, indent=2))


if __name__ == '__main__':
    main()
