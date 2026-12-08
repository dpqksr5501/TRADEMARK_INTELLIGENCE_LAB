"""Compare single and batched v4 retrieval against the same registered gallery."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .encoders import PluggableVisualEncoder
from .evaluate import audit_leakage, load_images, verify_manifest_images


def compare(encoder, gallery_images, query_images, gold, threshold):
    gallery = encoder.embed(gallery_images, batch_size=24)
    baseline = encoder.embed(query_images, batch_size=8)
    baseline_scores = baseline @ gallery.T
    reference_top = baseline_scores.argmax(axis=1)
    reference_accept = baseline_scores.max(axis=1) >= threshold
    present = gold >= 0
    results = {}
    for batch_size, reverse in ((1, False), (2, False), (8, True), (8, False)):
        start = perf_counter()
        vectors = encoder.embed(query_images[::-1] if reverse else query_images, batch_size=batch_size)
        elapsed = (perf_counter() - start) * 1000
        if reverse:
            vectors = vectors[::-1]
        cosine = np.clip(np.einsum('ij,ij->i', vectors, baseline), -1, 1)
        scores = vectors @ gallery.T
        top = scores.argmax(axis=1)
        accepted = scores.max(axis=1) >= threshold
        results['8_reversed' if reverse else str(batch_size)] = {
            'cosine_min': float(cosine.min()),
            'cosine_median': float(np.median(cosine)),
            'max_score_delta': float(np.abs(scores - baseline_scores).max()),
            'changed_top1': int(np.count_nonzero(top != reference_top)),
            'changed_threshold_decisions': int(np.count_nonzero(accepted != reference_accept)),
            'correct_top1': int(np.count_nonzero(top[present] == gold[present])),
            'accepted_correct_top1': int(np.count_nonzero(accepted[present] & (top[present] == gold[present]))),
            'accepted_absent': int(np.count_nonzero(accepted[~present])),
            'embed_ms_per_image': round(elapsed / len(query_images), 3),
        }
    patch_vectors, _ = encoder.embed_with_patches(query_images[:8], batch_size=1)
    patch_cosine = np.einsum('ij,ij->i', patch_vectors, baseline[:8])
    return {'version': encoder.version, 'device': f'{encoder.runtime.backend}:{encoder.runtime.device_name}',
            'batches': results,
            'patch_entry_cosine_min': float(np.clip(patch_cosine.min(), -1, 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lora-dir', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--manifest', type=Path, default=Path('data/brand_catalog_manifest.json'))
    parser.add_argument('--image-root', type=Path, default=Path('.lab/datasets/brands/images'))
    parser.add_argument('--hf-cache', type=Path, default=Path('.lab/hf-cache'))
    parser.add_argument('--threshold', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if not audit_leakage(manifest)['leakage_free']:
        raise ValueError('Batch consistency comparison requires a brand- and pixel-disjoint test split.')
    verify_manifest_images(manifest, args.image_root)
    rows = manifest['records']
    gallery = [row for row in rows if row['role'] == 'gallery' and not row.get('is_absent_brand')]
    queries = [row for row in rows if row['split'] == 'test' and
               (row['role'] == 'query' or row.get('is_absent_brand'))]
    gold_by_brand = {row['brand_id']: i for i, row in enumerate(gallery)}
    gold = np.array([gold_by_brand.get(row['brand_id'], -1) for row in queries])
    gallery_images, query_images = load_images(gallery, args.image_root), load_images(queries, args.image_root)
    report = {'gallery': len(gallery), 'present_queries': int(np.count_nonzero(gold >= 0)),
              'absent_queries': int(np.count_nonzero(gold < 0)), 'threshold': args.threshold}
    for candidate, use_batchnorm in (('legacy', False), ('singleton_bn', True)):
        encoder = PluggableVisualEncoder('trademark-lora', checkpoint_dir=args.lora_dir, cache_dir=args.hf_cache,
                                         device=args.device, single_item_batchnorm=use_batchnorm)
        report[candidate] = compare(encoder, gallery_images, query_images, gold, args.threshold)
        del encoder
    result = json.dumps(report, indent=2) + '\n'
    args.output.write_text(result, encoding='utf-8')
    print(result, flush=True)


if __name__ == '__main__':
    main()
