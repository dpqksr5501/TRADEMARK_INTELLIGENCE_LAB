"""Generate original geometric trademark fixtures and their pixel annotations."""

import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw


SHAPES = ('triangle', 'ring', 'cross', 'diamond', 'bars', 'star')
COLORS = ('#294d8d', '#9f4245', '#28775c', '#9b6430', '#6a4496', '#45525a')


def mark(draw, kind, box, color):
    x0, y0, x1, y1 = box
    w, h = x1 - x0 - 1, y1 - y0 - 1
    point = lambda x, y: (x0 + round(x * w), y0 + round(y * h))
    if kind == 'ring':
        draw.ellipse((point(0, 0), point(1, 1)), fill=color)
        draw.ellipse((point(.25, .25), point(.75, .75)), fill='white')
    elif kind == 'bars':
        for x in (0, .38, .76):
            draw.rectangle((point(x, .04), point(x+.2, .96)), fill=color)
    else:
        outlines = {
            'triangle': ((.5, 0), (1,1), (0,1)),
            'cross': ((.3,0), (.7,0), (.7,.3), (1,.3), (1,.7), (.7,.7), (.7,1),
                      (.3,1), (.3,.7), (0,.7), (0,.3), (.3,.3)),
            'diamond': ((.5,0), (1,.5), (.5,1), (0,.5)),
            'star': ((.5,0), (.62,.38), (1,.38), (.7,.62), (.82,1), (.5,.76),
                     (.18,1), (.3,.62), (0,.38), (.38,.38)),
        }
        draw.polygon([point(x, y) for x, y in outlines[kind]], fill=color)


def example(index, variant=0):
    image = Image.new('RGB', (224, 224), 'white')
    draw = ImageDraw.Draw(image)
    boxes = [(35, 42, 112, 122), (132, 117, 183, 178), (108, 57, 123, 72)]
    if variant == 1:
        boxes = [(49, 46, 126, 126), (136, 122, 190, 180), (115, 40, 128, 53)]
    if variant == 2:
        boxes = [(35, 42, 112, 122), (97, 103, 157, 165), (24, 73, 36, 85)]
    kinds = [SHAPES[index], SHAPES[(index + 2) % len(SHAPES)], SHAPES[(index + 4) % len(SHAPES)]]
    for offset, (kind, box) in enumerate(zip(kinds, boxes, strict=True)):
        mark(draw, kind, box, COLORS[(index + offset + variant) % len(COLORS)])
    return image, boxes


def write_fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index, shape in enumerate(SHAPES):
        image, boxes = example(index)
        filename = f'{shape}.png'
        image.save(directory / filename, 'PNG')
        records.append({'code': f'SYN-{index + 1:02}', 'name': f'Orbit {shape.title()}',
                        'image': filename, 'regions': boxes,
                        'region_labels': [SHAPES[(index + offset) % len(SHAPES)] for offset in (0, 2, 4)]})
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'trademarks': records}, indent=2) + '\n', encoding='utf-8')
    return path


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -m ml.datasets.fixtures <directory>')
    print(write_fixtures(Path(sys.argv[1]).resolve()))
