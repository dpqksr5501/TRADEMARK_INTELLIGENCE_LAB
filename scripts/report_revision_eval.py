"""Check that all paired methods saw identical pixels and export measurements and evidence."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scripts.benchmark_mono_shapes import hits
from scripts.benchmark_revision_objects import WEIGHT_SHA
from ml.retrieval.vision import CAR_CONTEXT_GAIN, CAR_RETRY_SCORE


def json_file(path):
    return json.loads(path.read_text(encoding='utf8'))


def groups(directory, family, methods):
    sets = {}
    for method in methods:
        rows = [json.loads(line) for line in (directory / f'{method}-{family}.jsonl').read_text().splitlines()]
        identities = [(r['group'], r['id'], r['pixels'], r['truth']) for r in rows]
        if len({(g, k) for g, k, _, _ in identities}) != len(rows):
            raise ValueError('Duplicate image in evaluation')
        if sets and identities != reference:
            raise ValueError(f'Unpaired inputs for {method}')
        reference = identities
        sets[method] = rows

    summary = {}
    evidence = []
    for method, rows in sets.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['group']].append(row)
        output = {}
        for group, items in grouped.items():
            per_class = defaultdict(Counter)
            location = 0
            for item in items:
                truth = [(n, b, None) for n, b in item['truth']]
                pred = item['predictions']
                location += hits([('_', b, None) for _, b, _ in truth],
                                 [dict(label='_', box=p['box']) for p in pred], 'box')
                for label in {n for n, _, _ in truth}:
                    target = [t for t in truth if t[0] == label]
                    per_class[label].update(total=len(target), hits=hits(target, pred, 'box'))
            output[group] = dict(images=len(items), instances=sum(i['count'] for i in items),
                box_only=location, name_and_box=sum(i['matched'] for i in items),
                name_and_mask=sum(i['mask_hits'] for i in items) if items[0]['mask_hits'] is not None else None,
                predicted=sum(len(i['predictions']) for i in items), by_name=per_class,
                p50_ms=round(float(np.median([i['ms'] for i in items])), 1),
                p95_ms=round(float(np.percentile([i['ms'] for i in items], 95)), 1),
                process_peak_mib=max(i['peak_mib'] for i in items))
        summary[method] = output
    for index, row in enumerate(next(iter(sets.values()))):
        evidence.append({**{k: row[k] for k in ('group','id','pixels','truth')},
                         'methods': {m: {k: rows[index][k] for k in
                             ('predictions','matched','mask_hits','ms','setup_ms','peak_mib')} for m, rows in sets.items()}})
    return summary, evidence


def retrieval(rows):
    result = {}
    for label in sorted({r['label'] for r in rows}):
        sample = [r for r in rows if r['label'] == label]
        scores = []
        attempted = accepted = 0
        for row in sample:
            if 'search' not in row:
                continue
            tight, context = row['search']
            retry = label == 'Car' and row['boxes'][0] != row['boxes'][1] and tight['score'] < CAR_RETRY_SCORE
            use_context = retry and context['score'] >= tight['score'] + CAR_CONTEXT_GAIN
            attempted += retry
            accepted += use_context
            row['final_roi_index'] = int(use_context)
            scores.append((tight, context if use_context else tight))
        result[label] = dict(queries=len(sample), located=len(scores),
            retries=attempted, accepted=accepted,
            unconditional_hit1=sum(r['search'][1]['rank'] == 1 for r in sample if 'search' in r),
            hit1=[sum(s[i]['rank'] == 1 for s in scores) for i in (0, 1)],
            hit5=[sum(s[i]['rank'] <= 5 for s in scores) for i in (0, 1)],
            gained_top1=sum(s[0]['rank'] > 1 and s[1]['rank'] == 1 for s in scores),
            lost_top1=sum(s[0]['rank'] == 1 and s[1]['rank'] > 1 for s in scores))
    return result


def main(directory, gallery_path, destination):
    marks, art_rows = groups(directory, 'marks', ['before','after','florence'])
    photos, photo_rows = groups(directory, 'photos', ['rf','florence'])
    expected = {'original':6, 'tabler':36, 'fresh':36, 'mixed':12, 'negative':10}
    if {g: r['images'] for g, r in marks['before'].items()} != expected or len(photo_rows) != 39:
        raise ValueError('Incomplete paired evaluation')
    confirmation, confirmation_rows = groups(directory, 'confirmation', ['rf','florence'])
    development, development_rows = groups(directory, 'development', ['rf','florence'])
    search = {g:json_file(directory/f'{g}-search.json') for g in ('dev','fresh','confirmation')}
    manifest = json_file(directory/'photos.json')
    if len(development_rows) != 24 or {r['id'] for r in development_rows} != {r['id'] for r in search['dev']}:
        raise ValueError('Unpaired development photos')
    final_manifest = json_file(directory/'confirmation.json')
    if len(final_manifest) != 36 or not ({r['id'] for r in confirmation_rows} ==
            {r['id'] for r in search['confirmation']} == {r['image_id'] for r in final_manifest}):
        raise ValueError('Incomplete confirmation cohort')
    if not ({r['id'] for r in search['fresh']} == {r['id'] for r in photo_rows} == {r['image_id'] for r in manifest}):
        raise ValueError('Unpaired photo search')
    gallery = json_file(gallery_path)
    old = gallery['gallery'] + gallery['query']
    for field in ('image_id','original','pixel_sha256'):
        if {r[field] for r in old} & {r[field] for r in manifest}:
            raise ValueError(f'Photo overlap on {field}')
        if {r[field] for r in old + manifest} & {r[field] for r in final_manifest}:
            raise ValueError(f'Confirmation overlap on {field}')
    result = dict(florence_weights_sha256=WEIGHT_SHA, summary=dict(marks=marks,photos=photos,confirmation=confirmation,development=development,
        retrieval={g:retrieval(rows) for g,rows in search.items()}),
        marks=art_rows, photos=photo_rows, confirmation=confirmation_rows, retrieval=search,
        development=development_rows, photo_sources=manifest + final_manifest + [r for r in gallery['query'] if r['label'] == 'Car'],
        reference_gallery=gallery['gallery'])
    profile = directory/'star-profile.json'
    if profile.exists():
        result['star_stage_measurement'] = json_file(profile)
    destination.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'))+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('gallery', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    main(args.directory, args.gallery, args.destination)
