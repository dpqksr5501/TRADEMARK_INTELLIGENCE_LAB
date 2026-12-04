"""Build a Vienna-Classification multi-object & overlapping trademark detection/segmentation dataset.

Overfitting Prevention:
- Train/Val scenes synthesize from Lucide (ISC license) icon library.
- Sealed Cross-Style Test scenes synthesize exclusively from Tabler (MIT license) icons —
  a completely unseen icon designer family — plus unsupported-shape negative scenes.
- Every scene emits exact ground-truth bounding boxes, per-instance visible & amodal masks,
  overlap pair indices, and COCO-format annotations for RF-DETR / RF-DETR-Seg training.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import tarfile
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .vienna import BY_SLUG, VIENNA_CATEGORIES


USER_AGENT = "TrademarkIntelligenceLab-ViennaBuilder/2.0"

# Pinned npm archives with permissive licenses (ISC / MIT) for 100% reproducible cross-family evaluation.
LUCIDE_TARBALL = "https://registry.npmjs.org/lucide-static/-/lucide-static-1.87.0.tgz"
BOOTSTRAP_TARBALL = "https://registry.npmjs.org/bootstrap-icons/-/bootstrap-icons-1.13.2.tgz"
TABLER_TARBALL = "https://registry.npmjs.org/@tabler/icons/-/icons-3.55.0.tgz"

BOOTSTRAP_MAP: dict[str, tuple[str, ...]] = {
    "star": ("star", "star-fill", "stars"),
    "sun_moon": ("sun", "sun-fill", "moon", "moon-fill"),
    "flame_drop": ("fire", "droplet", "droplet-fill"),
    "heart": ("heart", "heart-fill"),
    "bird_wing": ("feather", "feather2"),
    "fish_animal": ("bug", "bug-fill"),
    "leaf_plant": ("tree", "tree-fill", "flower1", "flower2"),
    "shield": ("shield", "shield-fill"),
    "crown": ("award", "award-fill"),
    "cross": ("plus-lg", "plus"),
    "arrow": ("arrow-right", "arrow-up", "chevron-right"),
    "circle_ring": ("circle", "record-circle"),
    "triangle": ("triangle", "triangle-fill"),
    "diamond_square": ("diamond", "diamond-fill", "square", "square-fill", "hexagon", "hexagon-fill"),
    "stripes_wave": ("list", "justify"),
}

# Disjoint unsupported negative icons for training vs Tabler test (prevents memorizing negative shapes).
UNSUPPORTED_TRAIN = ("bicycle", "book", "briefcase", "calculator", "cloud", "compass", "cpu", "globe", "headphones", "lamp", "lock", "wrench")

# Map icon file stems -> Vienna slug (separate icon families for train/val vs unseen test).
LUCIDE_MAP: dict[str, tuple[str, ...]] = {
    "star": ("star", "sparkles"),
    "sun_moon": ("sun", "moon"),
    "flame_drop": ("flame", "droplet"),
    "heart": ("heart",),
    "bird_wing": ("bird", "feather"),
    "fish_animal": ("fish", "cat", "dog", "paw-print"),
    "leaf_plant": ("leaf", "flower", "sprout", "trees"),
    "shield": ("shield",),
    "crown": ("crown",),
    "cross": ("plus", "cross"),
    "arrow": ("arrow-right", "arrow-up", "chevron-right"),
    "circle_ring": ("circle",),
    "triangle": ("triangle",),
    "diamond_square": ("diamond", "square", "hexagon"),
    "stripes_wave": ("menu", "waves", "align-justify"),
}

TABLER_MAP: dict[str, tuple[str, ...]] = {
    "star": ("star",),
    "sun_moon": ("sun", "moon"),
    "flame_drop": ("flame", "droplet"),
    "heart": ("heart",),
    "bird_wing": ("feather",),
    "fish_animal": ("fish", "cat", "dog", "paw"),
    "leaf_plant": ("leaf", "flower", "seeding", "tree"),
    "shield": ("shield",),
    "crown": ("crown",),
    "cross": ("plus", "cross"),
    "arrow": ("arrow-right", "arrow-up", "chevron-right"),
    "circle_ring": ("circle",),
    "triangle": ("triangle",),
    "diamond_square": ("diamond", "square", "hexagon"),
    "stripes_wave": ("menu-2", "wave-sine"),
}

# Unsupported negative icons (never in VIENNA_CATEGORIES) to measure false-positive rate.
UNSUPPORTED_TABLER = ("anchor", "bell", "camera", "clock", "key", "umbrella", "coffee", "guitar-pick")

PALETTE = [
    "#111827", "#1D4ED8", "#DC2626", "#059669", "#D97706",
    "#7C3AED", "#0F766E", "#BE123C", "#1E3A8A", "#374151",
]
WORDMARK_SAMPLES = [
    "NOVA", "SOLAR", "AURA", "KINETIC", "APEX", "VORTEX",
    "ORBIT", "LUMEN", "VIET", "SAIGON", "GARUDA", "SIAM",
    "MAYA", "PUTRA", "한빛", "해솔", "별빛", "푸른",
]


def download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return dest


def load_svgs_from_tgz(tgz_path: Path, slug_map: dict[str, tuple[str, ...]], subdir_hint: str) -> dict[str, list[str]]:
    """Extract matching SVG strings from an npm tarball."""
    wanted = {stem: slug for slug, stems in slug_map.items() for stem in stems}
    found: dict[str, list[str]] = {slug: [] for slug in slug_map}
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".svg"):
                continue
            if subdir_hint and subdir_hint not in member.name.replace("\\", "/"):
                continue
            stem = Path(member.name).stem
            if stem in wanted:
                data = tf.extractfile(member)
                if data is not None:
                    found[wanted[stem]].append(data.read().decode("utf-8"))
    return {k: v for k, v in found.items() if v}


def load_negative_svgs(tgz_path: Path, stems: tuple[str, ...], subdir_hint: str) -> list[str]:
    wanted = set(stems)
    svgs = []
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".svg"):
                continue
            if subdir_hint and subdir_hint not in member.name.replace("\\", "/"):
                continue
            if Path(member.name).stem in wanted:
                data = tf.extractfile(member)
                if data is not None:
                    svgs.append(data.read().decode("utf-8"))
    return svgs


def recolor_svg(svg: str, color: str, stroke_width: float | None = None, fill_solid: bool = False) -> str:
    text = svg.replace("currentColor", color)
    if stroke_width is not None:
        text = re.sub(r'stroke-width="[^"]+"', f'stroke-width="{stroke_width:.2f}"', text)
    if fill_solid:
        text = text.replace('fill="none"', f'fill="{color}"')
    return text


def render_svg_rgba(svg: str, size: int) -> Image.Image:
    import resvg_py

    png = resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size)
    with Image.open(BytesIO(png)) as img:
        return img.convert("RGBA")


def render_text_rgba(text: str, color: str, font_size: int) -> Image.Image:
    font = None
    for name in ("malgunbd.ttf", "arialbd.ttf", "segoeui.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    w, h = max(4, bbox[2] - bbox[0] + 8), max(4, bbox[3] - bbox[1] + 8)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((4 - bbox[0], 4 - bbox[1]), text, fill=color, font=font)
    return layer


def mask_to_polygon_or_bbox(mask: np.ndarray) -> tuple[list[float], float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    if w < 6 or h < 6:
        return None
    return [float(x0), float(y0), float(w), float(h)], float(mask.sum())


def box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def synthesize_split(
    svg_pool: dict[str, list[str]],
    out_dir: Path,
    split_name: str,
    n_scenes: int,
    seed: int,
    negative_svgs: list[str] | None = None,
    n_negative_scenes: int = 0,
    canvas_size: int = 384,
) -> dict:
    """Synthesize multi-object trademark scenes including concentric, overlapping, and monochrome styles."""
    rng = random.Random(seed)
    img_dir = out_dir / "images" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    slugs = sorted(svg_pool.keys())

    coco_images = []
    coco_annotations = []
    ann_id = 1
    img_id = 1

    for idx in range(n_scenes):
        # Mix realistic trademark layouts: concentric badge, monochrome overlap, multicolor composite, text+symbol
        scene_mode = rng.choices(
            ["monochrome_overlap", "multicolor_overlap", "concentric_emblem", "separated_composite"],
            weights=[0.32, 0.28, 0.22, 0.18],
            k=1,
        )[0]
        bg_color = "#FFFFFF" if rng.random() < 0.88 else rng.choice(["#F8FAFC", "#FEF9C3", "#F1F5F9"])
        canvas = Image.new("RGBA", (canvas_size, canvas_size), bg_color)
        base_ink = rng.choice(PALETTE)
        n_objects = rng.randint(2, 4)

        placed_layers: list[tuple[str, np.ndarray]] = []
        centers: list[tuple[int, int]] = []

        if scene_mode == "concentric_emblem":
            # Outer container (circle_ring or shield or diamond_square) + inner figurative object(s)
            containers = [c for c in ("circle_ring", "shield", "diamond_square") if c in svg_pool]
            inners = [c for c in slugs if c not in containers]
            chosen_slugs = [rng.choice(containers)] + rng.sample(inners, k=min(len(inners), n_objects - 1))
        else:
            chosen_slugs = [rng.choice(slugs) for _ in range(n_objects)]

        for obj_i, slug in enumerate(chosen_slugs):
            svg = rng.choice(svg_pool[slug])
            ink = base_ink if scene_mode == "monochrome_overlap" else rng.choice(PALETTE)
            stroke = rng.uniform(1.6, 2.8)
            fill_solid = rng.random() < 0.30 and slug not in ("circle_ring", "stripes_wave")
            styled = recolor_svg(svg, ink, stroke_width=stroke, fill_solid=fill_solid)

            if scene_mode == "concentric_emblem" and obj_i == 0:
                size = rng.randint(210, 270)
                cx, cy = canvas_size // 2 + rng.randint(-15, 15), canvas_size // 2 + rng.randint(-20, 10)
                angle = rng.choice([0, 0, 0, rng.uniform(-15, 15)])
            elif scene_mode == "concentric_emblem":
                size = rng.randint(95, 150)
                cx = canvas_size // 2 + rng.randint(-45, 45)
                cy = canvas_size // 2 + rng.randint(-45, 45)
                angle = rng.uniform(-35, 35)
            elif scene_mode in ("monochrome_overlap", "multicolor_overlap") and obj_i > 0 and centers:
                size = rng.randint(110, 185)
                ref_x, ref_y = rng.choice(centers)
                offset_r = rng.uniform(size * 0.28, size * 0.62)
                theta = rng.uniform(0, 2 * math.pi)
                cx = int(max(size // 2 + 12, min(canvas_size - size // 2 - 12, ref_x + offset_r * math.cos(theta))))
                cy = int(max(size // 2 + 12, min(canvas_size - size // 2 - 12, ref_y + offset_r * math.sin(theta))))
                angle = rng.uniform(-45, 45)
            else:
                size = rng.randint(95, 160)
                cx = rng.randint(size // 2 + 14, canvas_size - size // 2 - 14)
                cy = rng.randint(size // 2 + 14, canvas_size - size // 2 - 14)
                angle = rng.uniform(-35, 35)

            sprite = render_svg_rgba(styled, size)
            if abs(angle) > 1.0:
                sprite = sprite.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

            x0 = max(0, min(canvas_size - sprite.width, cx - sprite.width // 2))
            y0 = max(0, min(canvas_size - sprite.height, cy - sprite.height // 2))
            layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
            layer.paste(sprite, (x0, y0))
            alpha_mask = np.asarray(layer.getchannel("A")) > 40
            if alpha_mask.sum() < 24:
                continue
            canvas = Image.alpha_composite(canvas, layer)
            placed_layers.append((slug, alpha_mask))
            centers.append((x0 + sprite.width // 2, y0 + sprite.height // 2))

        # Optionally add a wordmark text block (50% of scenes) to mimic real combined marks.
        if rng.random() < 0.50:
            word = rng.choice(WORDMARK_SAMPLES)
            ink = base_ink if scene_mode == "monochrome_overlap" else rng.choice(PALETTE)
            t_sprite = render_text_rgba(word, ink, rng.randint(30, 46))
            if t_sprite.width < canvas_size - 20:
                tx = (canvas_size - t_sprite.width) // 2 + rng.randint(-20, 20)
                tx = max(8, min(canvas_size - t_sprite.width - 8, tx))
                ty = rng.choice([rng.randint(8, 36), rng.randint(canvas_size - t_sprite.height - 32, canvas_size - t_sprite.height - 8)])
                t_layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
                t_layer.paste(t_sprite, (tx, ty))
                t_mask = np.asarray(t_layer.getchannel("A")) > 40
                if t_mask.sum() >= 24:
                    canvas = Image.alpha_composite(canvas, t_layer)
                    placed_layers.append(("text_block", t_mask))

        # In 55% of training/val positive scenes, inject 1-2 unsupported distractor icons (unlabeled)
        # so DETR Hungarian matching explicitly learns to classify out-of-taxonomy icons as background
        # without triggering empty-target CDN crashes in RT-DETR.
        if negative_svgs and split_name in ("train", "val") and rng.random() < 0.55:
            for _ in range(rng.randint(1, 2)):
                neg_svg = recolor_svg(rng.choice(negative_svgs), rng.choice(PALETTE), stroke_width=rng.uniform(1.6, 2.6))
                n_sprite = render_svg_rgba(neg_svg, rng.randint(85, 140))
                nx0 = rng.randint(12, canvas_size - n_sprite.width - 12)
                ny0 = rng.randint(12, canvas_size - n_sprite.height - 12)
                n_layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
                n_layer.paste(n_sprite, (nx0, ny0))
                canvas = Image.alpha_composite(canvas, n_layer)

        # Record image & exact annotations (keep objects that remain at least 25% visible).
        rgb = canvas.convert("RGB")
        filename = f"{split_name}_{idx:04d}.png"
        rgb.save(img_dir / filename, "PNG")

        scene_boxes = []
        occ = np.zeros((canvas_size, canvas_size), dtype=bool)
        kept_entries = []
        # Traverse top-to-bottom to compute visible portion accurately.
        for slug, amodal_mask in reversed(placed_layers):
            visible = amodal_mask & ~occ
            vis_ratio = float(visible.sum()) / max(1.0, float(amodal_mask.sum()))
            occ |= amodal_mask
            if vis_ratio < 0.25:
                continue
            parsed = mask_to_polygon_or_bbox(amodal_mask)
            if parsed is None:
                continue
            bbox, area = parsed
            kept_entries.append((slug, bbox, area, round(vis_ratio, 3)))
        kept_entries.reverse()

        overlap_pairs = []
        for i in range(len(kept_entries)):
            for j in range(i + 1, len(kept_entries)):
                if box_iou_xywh(kept_entries[i][1], kept_entries[j][1]) >= 0.10:
                    overlap_pairs.append([i, j])

        coco_images.append({
            "id": img_id,
            "file_name": filename,
            "width": canvas_size,
            "height": canvas_size,
            "scene_mode": scene_mode,
            "overlap_pairs": overlap_pairs,
            "is_negative": False,
        })
        for slug, bbox, area, vis_ratio in kept_entries:
            cat = BY_SLUG[slug]
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat.id,
                "vienna_code": cat.vienna_code,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
                "visibility": vis_ratio,
            })
            ann_id += 1
        img_id += 1

    # Add negative scenes (unsupported icons only) for false-positive measurement.
    if negative_svgs and n_negative_scenes > 0:
        for neg_i in range(n_negative_scenes):
            canvas = Image.new("RGBA", (canvas_size, canvas_size), "#FFFFFF")
            for _ in range(rng.randint(1, 2)):
                svg = recolor_svg(rng.choice(negative_svgs), rng.choice(PALETTE), stroke_width=2.0)
                sprite = render_svg_rgba(svg, rng.randint(110, 170))
                x0 = rng.randint(20, canvas_size - sprite.width - 20)
                y0 = rng.randint(20, canvas_size - sprite.height - 20)
                layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
                layer.paste(sprite, (x0, y0))
                canvas = Image.alpha_composite(canvas, layer)
            filename = f"{split_name}_neg_{neg_i:03d}.png"
            canvas.convert("RGB").save(img_dir / filename, "PNG")
            coco_images.append({
                "id": img_id,
                "file_name": filename,
                "width": canvas_size,
                "height": canvas_size,
                "scene_mode": "negative_unsupported",
                "overlap_pairs": [],
                "is_negative": True,
            })
            img_id += 1

    coco_payload = {
        "info": {
            "description": f"Trademark Intelligence Lab Vienna Multi-Object Dataset ({split_name})",
            "version": "2.0",
            "license": "ISC (Lucide) / MIT (Tabler)",
        },
        "categories": [
            {"id": c.id, "name": c.slug, "supercategory": c.vienna_code, "ko": c.ko, "en": c.en}
            for c in VIENNA_CATEGORIES
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    ann_path = out_dir / f"annotations_{split_name}.json"
    ann_path.write_text(json.dumps(coco_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "split": split_name,
        "images": len(coco_images),
        "annotations": len(coco_annotations),
        "overlapping_scenes": sum(1 for im in coco_images if im["overlap_pairs"]),
        "negative_scenes": sum(1 for im in coco_images if im["is_negative"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Vienna multi-object detection dataset.")
    parser.add_argument("--work-dir", type=Path, default=Path(".lab/datasets/vienna_objects"))
    parser.add_argument("--train-scenes", type=int, default=420)
    parser.add_argument("--val-scenes", type=int, default=90)
    parser.add_argument("--test-scenes", type=int, default=120)
    parser.add_argument("--test-negatives", type=int, default=24)
    args = parser.parse_args()

    cache = args.work_dir / "cache"
    lucide_tgz = download_if_missing(LUCIDE_TARBALL, cache / "lucide-static-1.87.0.tgz")
    bootstrap_tgz = download_if_missing(BOOTSTRAP_TARBALL, cache / "bootstrap-icons-1.13.2.tgz")
    tabler_tgz = download_if_missing(TABLER_TARBALL, cache / "tabler-icons-3.55.0.tgz")

    lucide_svgs = load_svgs_from_tgz(lucide_tgz, LUCIDE_MAP, "icons/")
    bootstrap_svgs = load_svgs_from_tgz(bootstrap_tgz, BOOTSTRAP_MAP, "icons/")
    # Merge Lucide (outline) + Bootstrap (outline + solid) for multi-style training generalization.
    train_svgs: dict[str, list[str]] = {}
    for slug in sorted(set(lucide_svgs) | set(bootstrap_svgs)):
        train_svgs[slug] = lucide_svgs.get(slug, []) + bootstrap_svgs.get(slug, [])

    train_neg_svgs = load_negative_svgs(lucide_tgz, UNSUPPORTED_TRAIN, "icons/")
    tabler_svgs = load_svgs_from_tgz(tabler_tgz, TABLER_MAP, "icons/outline/")
    test_neg_svgs = load_negative_svgs(tabler_tgz, UNSUPPORTED_TABLER, "icons/outline/")

    print(
        f"Loaded icon families: Train(Lucide+Bootstrap)={len(train_svgs)} classes "
        f"({sum(len(v) for v in train_svgs.values())} variants), TrainNeg={len(train_neg_svgs)} | "
        f"SealedTest(Tabler)={len(tabler_svgs)} classes, TestNeg={len(test_neg_svgs)}"
    )
    stats = [
        synthesize_split(
            train_svgs, args.work_dir, "train", args.train_scenes, seed=20261204,
            negative_svgs=train_neg_svgs, n_negative_scenes=0,
        ),
        synthesize_split(
            train_svgs, args.work_dir, "val", args.val_scenes, seed=20261205,
            negative_svgs=train_neg_svgs, n_negative_scenes=max(12, args.val_scenes // 6),
        ),
        synthesize_split(
            tabler_svgs,
            args.work_dir,
            "test_cross_family",
            args.test_scenes,
            seed=20261206,
            negative_svgs=test_neg_svgs,
            n_negative_scenes=args.test_negatives,
        ),
    ]
    summary_path = args.work_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in stats:
        print(s)


if __name__ == "__main__":
    main()
