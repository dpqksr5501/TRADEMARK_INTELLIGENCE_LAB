"""Paired, CPU-only localization of named instances on exactly the same images."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

import psutil
from scripts.benchmark_mono_shapes import TABLER, independent, negatives, originals, hits
from scripts.benchmark_real_photos import load_photo
from scripts.compare_photo_detectors import scene_annotations
from scripts.prepare_revision_eval import ART_SEED, PHOSPHOR

WEIGHT_SHA = 'ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42'
ALIASES = {
    'five pointed star':'star', 'five-pointed star':'star', 'star shape':'star',
    'diamond shape':'diamond', 'triangle shape':'triangle', 'plus sign':'cross',
    'three bars':'bars', 'three lines':'bars', 'circular ring':'ring',
    'automobile':'car', 'motorbike':'motorcycle', 'bike':'bicycle', 'man':'person',
    'woman':'person', 'boy':'person', 'girl':'person', 'child':'person', 'people':'person',
}


def marks(work, subset):
    sets = {'original': originals(),
            'tabler': independent(work/'mono-eval-tabler', TABLER, 74029),
            'fresh': independent(work/'revision-eval/phosphor', PHOSPHOR, ART_SEED),
            'mixed': independent(work/'revision-eval/phosphor', PHOSPHOR, ART_SEED+1, mixed=True),
            'negative': negatives(work/'revision-eval/phosphor', PHOSPHOR)}
    for group, scenes in sets.items():
        if subset and group not in subset:
            continue
        for key, image, truth in scenes:
            yield group, key, image, truth


def photos(work, manifest, development):
    root = work/'openimages-photo-qa'
    rows = json.loads((manifest or work/'revision-eval/photos.json').read_text(encoding='utf8'))
    if development:
        rows = [r for r in rows['query'] if r['label'] == 'Car']
    truth = scene_annotations(root, rows)
    for row in rows:
        key = row['image_id']
        yield 'photo', key, load_photo(root,row), [(label, box, None) for label,box in truth[key]]


def florence(path):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    from hashlib import file_digest
    with (path/'model.safetensors').open('rb') as source:
        if file_digest(source,'sha256').hexdigest() != WEIGHT_SHA:
            raise ValueError('Unexpected Florence weights')
    torch.set_num_threads(int(os.environ.get('LAB_CPU_THREADS','2')))
    model = Florence2ForConditionalGeneration.from_pretrained(path, local_files_only=True,
                                                              dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    def predict(image):
        task = '<OD>'
        inputs = proc(text=task, images=image, return_tensors='pt')
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=512, num_beams=3, do_sample=False)
        text = proc.batch_decode(ids, skip_special_tokens=False)[0]
        data = proc.post_process_generation(text=text, task=task, image_size=image.size)[task]
        output = []
        for box,name in zip(data['bboxes'],data['labels'],strict=True):
            label = re.sub(r'\s+', ' ', name.strip().lower())
            output.append(dict(box=box, label=ALIASES.get(label,label), raw=name))
        return output
    return predict


def make_predictor(args):
    if args.model == 'florence':
        return florence(args.work/'models/florence-2-base-ft')
    if args.model == 'rf':
        from ml.detection.photo_detection import PhotoDetector, SCENE_LIMIT
        rf = PhotoDetector(args.work/'models/rf-detr-small')
        return lambda image: [dict(box=b, label=n) for b,n,_ in rf.boxes(image,limit=SCENE_LIMIT)]
    from ml.detection.mono_shapes import fit_shapes
    if args.model == 'before':
        return lambda image: fit_shapes(image, recover_stars=False, recover_outlines=False)
    return lambda image: fit_shapes(image, recover_outlines=False)


def peak_mib(process):
    if os.name == 'nt':
        return process.memory_info().peak_wset / 2**20
    import resource
    import sys
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == 'darwin' else 1024)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work',type=lambda p: Path(p).resolve())
    parser.add_argument('model',choices=['before','after','rf','florence'])
    parser.add_argument('family',choices=['marks','photos'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--subset',nargs='+')
    parser.add_argument('--manifest', type=Path, help='Paired real-photo cohort for this run.')
    parser.add_argument('--development', action='store_true', help='Use previously studied cars from the gallery/query manifest.')
    args = parser.parse_args()
    tick = perf_counter()
    predict = make_predictor(args)
    setup = (perf_counter()-tick)*1000
    scenes = photos(args.work, args.manifest, args.development) if args.family == 'photos' else marks(args.work, args.subset)
    process = psutil.Process()
    with args.output.open('w',encoding='utf8') as stream:
        for group,key,image,truth in scenes:
            start = perf_counter()
            output = predict(image)
            elapsed = (perf_counter()-start)*1000
            star = [item for item in truth if item[0]=='star']
            mask_method = args.model in ('before','after')
            log = dict(group=group,id=key,pixels=sha256(image.tobytes()).hexdigest(),
                       truth=[(n,b) for n,b,_ in truth],
                       predictions=[{k:v for k,v in item.items() if k!='silhouette'} for item in output],
                       count=len(truth), matched=hits(truth,output,'box'), stars=len(star), star_hits=hits(star,output,'box'),
                       mask_hits=hits(truth,output,'mask') if mask_method else None,
                       ms=round(elapsed,2), setup_ms=round(setup,2),
                       peak_mib=round(peak_mib(process), 1))
            stream.write(json.dumps(log)+'\n')
            stream.flush()


if __name__ == '__main__':
    main()
