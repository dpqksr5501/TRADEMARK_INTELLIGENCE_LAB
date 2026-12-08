"""Compare whole-scene, one-to-one instance and amodal mask results on a frozen icon family."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from ml.detection.mono_shapes import fit_shapes
from scripts.audit_shape_masks import fit
from scripts.benchmark_module_shapes import FRESH
from scripts.benchmark_mono_shapes import independent, negatives, originals


def evaluate(scenes, *, ring_comparison=False):
    report = {}
    methods = ('before-ring', 'current') if ring_comparison else ('legacy', 'contour')
    for method in methods:
        totals = Counter()
        timings = []
        for _, image, truth in scenes:
            start = perf_counter()
            if method in ('legacy', 'contour', 'before-ring'):
                with patch('ml.detection.mono_shapes.isolated_ring', return_value=None):
                    proposed = fit_shapes(image, contour_aware=method != 'legacy')
            else:
                proposed = fit_shapes(image)
            timings.append((perf_counter() - start) * 1000)
            boxes = fit(truth, proposed)
            masks = fit(truth, proposed, mask=True)
            totals.update(truth=len(truth), proposed=len(proposed), name_and_box=len(boxes),
                          name_and_mask=len(masks), whole_scene=int(len(boxes) == len(truth) == len(proposed)))
        report[method] = {**totals, 'scenes': len(scenes), 'false_proposals': totals['proposed'] - totals['name_and_box'],
                          'p95_ms': round(float(np.percentile(timings, 95)), 2)}
    return report


def ring_scenes(known):
    for index, (key, image, truth) in enumerate(known):
        paper, ink = ('#25303d', '#d9b375') if index % 4 == 1 else ('#f8f6f0', '#254449')
        for offset, item in enumerate(truth):
            if item[0] == 'ring':
                isolated = Image.new('RGB', image.size, paper)
                isolated.paste(ink, (0, 0, *image.size), item[2])
                yield f'{key}-{offset}', isolated, [item]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('icons', type=Path, help='Directory with the nine normalized fixtures.')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare-isolated-ring', action='store_true')
    args = parser.parse_args()
    # Build the stencil bank before measuring either setting.
    fit_shapes(next(originals())[1])
    known = list(independent(args.icons, FRESH, args.seed))
    modes = {'original': list(originals()), 'known': known,
             'mixed': list(independent(args.icons, FRESH, args.seed + 1, mixed=True)),
             'negative': list(negatives(args.icons, FRESH))}
    if args.compare_isolated_ring:
        modes['isolated_ring'] = list(ring_scenes(known))
    result = {'seed': args.seed, **{name: evaluate(scenes, ring_comparison=args.compare_isolated_ring)
                                  for name, scenes in modes.items()}}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
