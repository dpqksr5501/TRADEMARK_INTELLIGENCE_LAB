"""Build a reproducible real-brand logo dataset (CNCF Artwork + Simple Icons CC0) with brand-disjoint splits.

Licensing & Compliance:
- CNCF Artwork: CC-BY-4.0 / Apache-2.0 files; trademarks remain property of Linux Foundation / CNCF projects.
- Simple Icons: CC0-1.0 SVG files; depicted marks remain trademarks of their respective owners.
- Git stores only the pinned manifest (commit SHAs, URLs, file SHA-256, metadata, splits) so any workstation
  (local AMD ROCm, company NVIDIA CUDA, or CPU) reproduces the exact same database with one command.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont


CNCF_REVISION = "64e9b173afa1ce482702ffa85d3f6cf60b49835a"
SIMPLE_ICONS_REVISION = "14.15.0"  # Pinned release tag for deterministic reproduction
USER_AGENT = "TrademarkIntelligenceLab-DatasetBuilder/2.0"

# Curated real-world global brand slugs from Simple Icons spanning diverse industries & Nice classes.
# Each entry maps slug -> (Nice classes, optional Korean/multilingual aliases for phonetic/conceptual search).
SIMPLE_ICON_NICE_HINTS: dict[str, tuple[list[int], list[str]]] = {
    "apple": ([9, 42], ["애플", "사과"]),
    "samsung": ([9, 42], ["삼성", "삼성전자"]),
    "google": ([9, 35, 42], ["구글"]),
    "microsoft": ([9, 42], ["마이크로소프트"]),
    "amazon": ([35, 42], ["아마존"]),
    "nike": ([25], ["나이키"]),
    "adidas": ([25], ["아디다스"]),
    "puma": ([25], ["퓨마"]),
    "starbucks": ([30, 43], ["스타벅스"]),
    "mcdonalds": ([43], ["맥도날드"]),
    "cocacola": ([30, 43], ["코카콜라"]),
    "toyota": ([12], ["토요타", "도요타"]),
    "hyundai": ([12], ["현대", "현대자동차"]),
    "kia": ([12], ["기아"]),
    "honda": ([12], ["혼다"]),
    "bmw": ([12], ["비엠더블유"]),
    "mercedes": ([12], ["메르세데스", "벤츠"]),
    "audi": ([12], ["아우디"]),
    "volkswagen": ([12], ["폭스바겐"]),
    "ford": ([12], ["포드"]),
    "ferrari": ([12], ["페라리"]),
    "porsche": ([12], ["포르쉐"]),
    "tesla": ([12, 9], ["테슬라"]),
    "naver": ([9, 35, 42], ["네이버"]),
    "kakao": ([9, 35, 42], ["카카오"]),
    "kakaotalk": ([9, 38], ["카카오톡"]),
    "line": ([9, 38], ["라인"]),
    "shopee": ([35, 42], ["쇼피"]),
    "grab": ([39, 42], ["그랩"]),
    "visa": ([36], ["비자"]),
    "mastercard": ([36], ["마스터카드"]),
    "paypal": ([36], ["페이팔"]),
    "stripe": ([36, 42], ["스트라이프"]),
    "docker": ([9, 42], ["도커"]),
    "kubernetes": ([9, 42], ["쿠버네티스"]),
    "github": ([9, 42], ["깃허브"]),
    "gitlab": ([9, 42], ["깃랩"]),
    "cloudflare": ([9, 42], ["클라우드플레어"]),
    "netflix": ([41, 9], ["넷플릭스"]),
    "spotify": ([41, 9], ["스포티파이"]),
    "youtube": ([41, 38], ["유튜브"]),
    "instagram": ([38, 42], ["인스타그램"]),
    "adobe": ([9, 42], ["어도비"]),
    "figma": ([9, 42], ["피그마"]),
    "notion": ([9, 42], ["노션"]),
    "slack": ([9, 38, 42], ["슬랙"]),
    "openai": ([9, 42], ["오픈에이아이"]),
    "anthropic": ([9, 42], ["앤트로픽"]),
    "nvidia": ([9, 42], ["엔비디아"]),
    "amd": ([9, 42], ["에이엠디"]),
    "intel": ([9, 42], ["인텔"]),
    "sony": ([9, 41], ["소니"]),
    "nintendo": ([9, 28, 41], ["닌텐도"]),
    "lg": ([9, 11], ["엘지"]),
}


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def assign_split(brand_id: str) -> str:
    """Deterministic brand-disjoint split: 60% train, 20% val, 20% sealed test."""
    bucket = int(sha256(f"til-brand-split-v2:{brand_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "val"
    return "test"


def flatten_rgba(raw: bytes, max_side: int = 512) -> Image.Image:
    with Image.open(BytesIO(raw)) as img:
        rgba = img.convert("RGBA")
        if max(rgba.size) > max_side:
            rgba.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas


def render_svg_to_rgb(svg_str: str, size: int = 384, bg: str = "#FFFFFF") -> Image.Image:
    """Render SVG cleanly via resvg_py (fast Rust renderer, no native Cairo DLL required on Windows)."""
    import resvg_py

    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=size, height=size)
    with Image.open(BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas


def make_wordmark_combo(symbol: Image.Image, title: str, layout: str = "horizontal", fill_hex: str = "111827") -> Image.Image:
    """Create a realistic horizontal or stacked brand lockup (symbol + title) for multi-variant matching."""
    color = tuple(int(fill_hex[i:i + 2], 16) for i in (0, 2, 4))
    font = None
    for candidate in ("arialbd.ttf", "arial.ttf", "segoeui.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(candidate, 46)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    dummy = Image.new("RGB", (10, 10), "white")
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), title, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])

    sym_side = 128
    sym = symbol.copy()
    sym.thumbnail((sym_side, sym_side), Image.Resampling.LANCZOS)
    pad = 28
    gap = 22

    if layout == "horizontal":
        w = pad * 2 + sym.width + gap + tw
        h = pad * 2 + max(sym.height, th)
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(sym, (pad, (h - sym.height) // 2))
        ImageDraw.Draw(canvas).text((pad + sym.width + gap, (h - th) // 2 - bbox[1]), title, fill=color, font=font)
        return canvas

    w = pad * 2 + max(sym.width, tw)
    h = pad * 2 + sym.height + gap + th
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(sym, ((w - sym.width) // 2, pad))
    ImageDraw.Draw(canvas).text(((w - tw) // 2 - bbox[0], pad + sym.height + gap - bbox[1]), title, fill=color, font=font)
    return canvas


def collect_cncf_brands(cache_dir: Path, img_dir: Path, max_brands: int = 160) -> list[dict]:
    """Fetch real CNCF project logos with official horizontal/stacked/icon & color/black variants."""
    tree_path = cache_dir / f"cncf-tree-{CNCF_REVISION[:12]}.json"
    if not tree_path.exists():
        tree_url = f"https://api.github.com/repos/cncf/artwork/git/trees/{CNCF_REVISION}?recursive=1"
        tree_path.write_bytes(fetch_bytes(tree_url))
    tree = json.loads(tree_path.read_text(encoding="utf-8-sig"))
    if tree.get("sha") != CNCF_REVISION or tree.get("truncated"):
        raise ValueError("CNCF tree mismatch or truncated.")

    by_project: dict[str, dict[str, dict]] = {}
    for entry in tree["tree"]:
        parts = entry["path"].split("/")
        if (
            len(parts) == 5
            and parts[0] == "projects"
            and parts[2] in ("horizontal", "stacked", "icon")
            and parts[3] in ("color", "black")
            and parts[4] == f"{parts[1]}-{parts[2]}-{parts[3]}.png"
            and 500 <= entry.get("size", 0) <= 600_000
        ):
            variant_key = f"{parts[2]}_{parts[3]}"
            by_project.setdefault(parts[1], {})[variant_key] = entry

    eligible = [
        name for name, variants in sorted(by_project.items())
        if "horizontal_color" in variants and ("icon_color" in variants or "stacked_color" in variants)
    ]
    eligible.sort(key=lambda n: sha256(f"cncf-v2:{n}".encode("utf-8")).hexdigest())
    selected = eligible[:max_brands]

    tasks = []
    for project in selected:
        brand_id = f"cncf:{project}"
        split = assign_split(brand_id)
        for variant_key, blob in sorted(by_project[project].items()):
            tasks.append((project, brand_id, split, variant_key, blob))

    out_dir = img_dir / "cncf"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_dir / "cncf_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def process_one(task):
        project, brand_id, split, variant_key, blob = task
        source_url = f"https://raw.githubusercontent.com/cncf/artwork/{CNCF_REVISION}/{quote(blob['path'])}"
        raw_file = raw_dir / f"{project}-{variant_key}.png"
        out_file = out_dir / f"{project}-{variant_key}.png"
        try:
            raw = raw_file.read_bytes() if raw_file.exists() else fetch_bytes(source_url)
            if sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest() != blob["sha"]:
                raw = fetch_bytes(source_url)
                if sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest() != blob["sha"]:
                    return None
            if not raw_file.exists():
                raw_file.write_bytes(raw)
            flat = flatten_rgba(raw, max_side=512)
            flat.save(out_file, "PNG")
            role = "gallery" if variant_key == "horizontal_color" else "query"
            display_name = project.replace("-", " ").title()
            return {
                "id": f"CNCF-{project.upper()}-{variant_key.upper()}",
                "brand_id": brand_id,
                "name": display_name,
                "aliases": [project],
                "source_dataset": "cncf/artwork",
                "license": "CC-BY-4.0 / Apache-2.0 (Linux Foundation Trademark Guidelines apply)",
                "source_url": source_url,
                "nice_classes": [9, 42],
                "split": split,
                "role": role,
                "variant": variant_key,
                "rel_path": f"cncf/{out_file.name}",
                "raw_sha": sha256(raw).hexdigest(),
                "pixel_sha": sha256(flat.tobytes()).hexdigest(),
                "size": list(flat.size),
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = [r for r in pool.map(process_one, tasks) if r is not None]
    return records


def slugify_simple_icon(title: str) -> str:
    slug = title.lower()
    replacements = {"+": "plus", ".": "dot", "&": "and", "đ": "d", "ħ": "h", "ı": "i", "ĸ": "k", "ŀ": "l", "ł": "l", "ß": "ss", "ŧ": "t"}
    for k, v in replacements.items():
        slug = slug.replace(k, v)
    return re.sub(r"[^a-z0-9]", "", slug)


def collect_simple_icons(cache_dir: Path, img_dir: Path, max_brands: int = 240) -> list[dict]:
    """Fetch CC0 Simple Icons real brand SVGs and render official brand-color, mono, and lockup variants."""
    meta_path = cache_dir / f"simple-icons-{SIMPLE_ICONS_REVISION}.json"
    if not meta_path.exists():
        meta_url = f"https://raw.githubusercontent.com/simple-icons/simple-icons/{SIMPLE_ICONS_REVISION}/_data/simple-icons.json"
        meta_path.write_bytes(fetch_bytes(meta_url))
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    icons = payload["icons"] if isinstance(payload, dict) else payload

    # Prioritize curated well-known global brands first, then deterministically sample across the rest.
    indexed = []
    for item in icons:
        slug = item.get("slug") or slugify_simple_icon(item["title"])
        hex_color = item.get("hex", "111827")
        priority = 0 if slug in SIMPLE_ICON_NICE_HINTS else 1
        order_key = sha256(f"si-v2:{slug}".encode("utf-8")).hexdigest()
        indexed.append((priority, order_key, slug, item["title"], hex_color))
    indexed.sort(key=lambda x: (x[0], x[1]))
    chosen = indexed[:max_brands]

    out_dir = img_dir / "simple_icons"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = cache_dir / "simple_icons_svg"
    svg_dir.mkdir(parents=True, exist_ok=True)

    def process_brand(entry):
        _, _, slug, title, hex_color = entry
        svg_url = f"https://raw.githubusercontent.com/simple-icons/simple-icons/{SIMPLE_ICONS_REVISION}/icons/{slug}.svg"
        svg_file = svg_dir / f"{slug}.svg"
        try:
            svg_raw = svg_file.read_bytes() if svg_file.exists() else fetch_bytes(svg_url)
            if not svg_file.exists():
                svg_file.write_bytes(svg_raw)
            svg_text = svg_raw.decode("utf-8")
            raw_sha = sha256(svg_raw).hexdigest()

            # Build colorized & monochrome padded SVG strings (24x24 viewBox -> padded 32x32 for clean margins).
            # Avoid light-on-white invisible icons by darkening very bright brand colors.
            r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            safe_hex = "1F2937" if luma > 215 else hex_color

            path_match = re.search(r'<path[^>]*\bd="([^"]+)"', svg_text)
            if not path_match:
                return []
            d_attr = path_match.group(1)

            def make_svg(fill: str, bg_rect: str = "") -> str:
                return (
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 32 32" width="384" height="384">'
                    f'{bg_rect}<path d="{d_attr}" fill="#{fill}"/></svg>'
                )

            brand_id = f"si:{slug}"
            split = assign_split(brand_id)
            nice, aliases = SIMPLE_ICON_NICE_HINTS.get(slug, ([9, 42], []))

            color_icon = render_svg_to_rgb(make_svg(safe_hex), size=320, bg="#FFFFFF")
            mono_icon = render_svg_to_rgb(make_svg("111111"), size=320, bg="#FFFFFF")
            inverted_icon = render_svg_to_rgb(
                make_svg("FFFFFF", f'<rect x="-4" y="-4" width="32" height="32" rx="4" fill="#{safe_hex}"/>'),
                size=320,
                bg="#FFFFFF",
            )
            horiz_lockup = make_wordmark_combo(color_icon, title, layout="horizontal", fill_hex=safe_hex)
            stacked_lockup = make_wordmark_combo(color_icon, title, layout="stacked", fill_hex="111827")

            variants = [
                ("horizontal_color", "gallery", horiz_lockup),
                ("icon_color", "query", color_icon),
                ("icon_black", "query", mono_icon),
                ("icon_inverted", "query", inverted_icon),
                ("stacked_color", "query", stacked_lockup),
            ]
            rows = []
            for vname, role, image in variants:
                out_file = out_dir / f"{slug}-{vname}.png"
                image.save(out_file, "PNG")
                rows.append({
                    "id": f"SI-{slug.upper()}-{vname.upper()}",
                    "brand_id": brand_id,
                    "name": title,
                    "aliases": list(dict.fromkeys([slug, *aliases])),
                    "source_dataset": "simple-icons/simple-icons",
                    "license": "CC0-1.0 (SVG file; underlying trademark belongs to respective owner)",
                    "source_url": svg_url,
                    "nice_classes": nice,
                    "split": split,
                    "role": role,
                    "variant": vname,
                    "rel_path": f"simple_icons/{out_file.name}",
                    "raw_sha": raw_sha,
                    "pixel_sha": sha256(image.tobytes()).hexdigest(),
                    "size": list(image.size),
                })
            return rows
        except Exception:
            return []

    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(process_brand, chosen):
            rows.extend(batch)
    return rows


def mark_absent_test_brands(records: list[dict], absent_ratio: float = 0.25) -> None:
    """Reserve a disjoint subset of test brands as unregistered ('absent') queries for FPR evaluation."""
    test_brands = sorted({r["brand_id"] for r in records if r["split"] == "test"})
    n_absent = max(10, int(len(test_brands) * absent_ratio))
    absent_set = set(test_brands[:n_absent])
    for rec in records:
        if rec["brand_id"] in absent_set:
            rec["is_absent_brand"] = True
            rec["role"] = "absent"
        else:
            rec["is_absent_brand"] = False


def build_dataset(
    work_dir: Path,
    manifest_out: Path,
    cncf_brands: int = 160,
    simple_icon_brands: int = 240,
) -> dict:
    cache_dir = work_dir / "cache"
    img_dir = work_dir / "images"
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    cncf_rows = collect_cncf_brands(cache_dir, img_dir, max_brands=cncf_brands)
    si_rows = collect_simple_icons(cache_dir, img_dir, max_brands=simple_icon_brands)
    raw_records = cncf_rows + si_rows

    # Strict data hygiene: drop duplicate brands sharing identical pixel hashes (e.g., CNCF rebrands
    # like chubaofs -> cubefs) or identical normalized names across datasets to guarantee zero leakage.
    seen_pixels_to_brand: dict[str, str] = {}
    seen_norm_name_to_brand: dict[str, str] = {}
    dropped_brands: set[str] = set()
    for r in raw_records:
        bid = r["brand_id"]
        if bid in dropped_brands:
            continue
        norm = re.sub(r"[^a-z0-9]", "", r["name"].lower())
        if norm and norm in seen_norm_name_to_brand and seen_norm_name_to_brand[norm] != bid:
            dropped_brands.add(bid)
            continue
        if r["pixel_sha"] in seen_pixels_to_brand and seen_pixels_to_brand[r["pixel_sha"]] != bid:
            dropped_brands.add(bid)
            continue
        if norm:
            seen_norm_name_to_brand[norm] = bid
        seen_pixels_to_brand[r["pixel_sha"]] = bid

    records = [r for r in raw_records if r["brand_id"] not in dropped_brands]
    mark_absent_test_brands(records)

    # Deduplicate any accidental identical pixel images across different brands (leakage hygiene).
    summary = {
        "schema_version": "til-brand-catalog-v2",
        "cncf_revision": CNCF_REVISION,
        "simple_icons_revision": SIMPLE_ICONS_REVISION,
        "total_images": len(records),
        "total_brands": len({r["brand_id"] for r in records}),
        "splits": {
            s: {
                "brands": len({r["brand_id"] for r in records if r["split"] == s}),
                "images": sum(1 for r in records if r["split"] == s),
            }
            for s in ("train", "val", "test")
        },
        "absent_test_brands": len({r["brand_id"] for r in records if r.get("is_absent_brand")}),
        "records": records,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reproducible real-brand logo dataset.")
    parser.add_argument("--work-dir", type=Path, default=Path(".lab/datasets/brands"))
    parser.add_argument("--manifest", type=Path, default=Path("data/brand_catalog_manifest.json"))
    parser.add_argument("--cncf-brands", type=int, default=160)
    parser.add_argument("--simple-icon-brands", type=int, default=240)
    args = parser.parse_args()

    result = build_dataset(args.work_dir, args.manifest, args.cncf_brands, args.simple_icon_brands)
    print(
        f"Built brand catalog: {result['total_brands']} brands, {result['total_images']} images | "
        f"splits={result['splits']} | absent_test_brands={result['absent_test_brands']}"
    )


if __name__ == "__main__":
    main()
