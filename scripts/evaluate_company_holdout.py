"""Evaluate an authorized, private blind set entirely offline using the site ranking and shape fitter."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image
from ml.datasets.fixtures import SHAPES
from ml.detection.mono_shapes import fit_shapes
from ml.retrieval.vision import DinoEncoder, decode_image, perceptual_hash, pixel_hash, validate_regions
from ml.retrieval.wordmarks import WordmarkReader, check_weights, compare_wordmarks, describe_wordmark
from scripts.audit_module_release import lower
from scripts.benchmark_mono_shapes import hits

MAX_EVALUATION_GALLERY = 2_000


def evaluate(manifest, model_dir, ocr_dir):
    data=json.loads(manifest.read_text(encoding='utf8'))
    base=manifest.resolve().parent
    development=set(data['development_families'])
    samples=data['queries']+data['scenes']
    if not samples: raise ValueError('Provide at least one blind query or annotated scene.')
    for field in ('gallery','queries','scenes'):
        records=data[field]
        if len({r['id'] for r in records})!=len(records): raise ValueError('Repeated ID in '+field)
        for r in records:
            if not r['family'] or r['family'] in development:
                raise ValueError('Blank or development family in '+field+': '+r['id'])
    def local(filename):
        p=(base/filename).resolve(strict=True)
        if not p.is_relative_to(base): raise ValueError('Input escaped the evaluation folder')
        return p
    def image(r):
        return decode_image(local(r['image']).read_bytes())
    development_images=[]
    for filename in data.get('development_images',[]):
        reference=decode_image(local(filename).read_bytes())
        development_images.append((filename,pixel_hash(reference),int(perceptual_hash(reference),16)))
    warnings=[]
    def audit_input(row,im):
        key=pixel_hash(im)
        phash=int(perceptual_hash(im),16)
        for filename,prior,ph in development_images:
            if prior==key: raise ValueError('Development pixels repeated in '+row['id'])
            if (ph^phash).bit_count()<=4:
                warnings.append({'id':row['id'],'development_file':filename,'distance':(ph^phash).bit_count()})
        return key
    engine=reader=None
    index={}
    gallery_pixels=set()
    if data['queries']:
        if not (0 < len(data['gallery']) <= MAX_EVALUATION_GALLERY and model_dir and ocr_dir):
            raise ValueError('Provide the gallery and both local model directories for retrieval.')
        engine=DinoEncoder(model_dir)
        check_weights(ocr_dir)
        reader=WordmarkReader(ocr_dir)
        for g in data['gallery']:
            im=image(g)
            key=audit_input(g,im)
            if key in gallery_pixels: raise ValueError('Duplicate gallery pixels: '+g['id'])
            gallery_pixels.add(key)
            index[g['id']]=(g['name'],describe_wordmark(im,engine,reader))
    results=[]
    counts=defaultdict(lambda:[0,0,0])
    query_pixels=set()
    for r in data['queries']:
        im=image(r)
        key=audit_input(r,im)
        if key in query_pixels or key in gallery_pixels: raise ValueError('Repeated query pixels: '+r['id'])
        query_pixels.add(key)
        correct=set(r['correct_codes'])
        if correct-index.keys(): raise ValueError('Missing target in gallery: '+r['id'])
        desc=describe_wordmark(im,engine,reader)
        scores={code:compare_wordmarks(desc,d,name) for code,(name,d) in index.items()}
        best=max((scores[c] for c in correct),default=None)
        rank=(1+sum(s>=best-1e-7 for c,s in scores.items() if c not in correct)) if correct else None
        results.append(dict(id=r['id'],family=r['family'],rank=rank,top_score=max(scores.values())))
    placements=[]
    scene_pixels=set()
    for r in data['scenes']:
        im=image(r)
        key=audit_input(r,im)
        if key in scene_pixels: raise ValueError('Repeated annotated scene: '+r['id'])
        scene_pixels.add(key)
        truth=[]
        for o in r['objects']:
            if o['label'] not in SHAPES: raise ValueError('Annotate supported primitives; list other objects as context.')
            box,=validate_regions([o['box']],im.size)
            mask=None
            if o.get('mask'):
                with Image.open(local(o['mask'])) as m: mask=m.convert('L')
                if mask.size!=im.size: raise ValueError('Mask needs original image dimensions.')
            truth.append((o['label'],box,mask))
        pred=fit_shapes(im)
        matched=hits(truth,pred,'box')
        masked=[t for t in truth if t[2] is not None]
        for label in SHAPES:
            observed=[t for t in truth if t[0]==label]
            c=counts[label]
            c[0]+=hits(observed,pred,'box')
            c[1]+=len(observed)
            c[2]+=sum(p['label']==label for p in pred)
        placements.append(dict(id=r['id'],family=r['family'],truth=len(truth),proposed=len(pred),hits=matched,
                          annotated_masks=len(masked),mask_hits=hits(masked,pred,'mask'),
                          complete=matched==len(truth)==len(pred)))
    known=[r for r in results if r['rank'] is not None]
    unknown=[r for r in results if r['rank'] is None]
    top1=sum(r['rank']==1 for r in known)
    families=defaultdict(list)
    for r in known: families[r['family']].append(r['rank']==1)
    summary=dict(positive=len(known),top1=top1,top5=sum(r['rank']<=5 for r in known),
                 positive_families=len(families),absent=len(unknown),absent_top_score_ge_090=sum(r['top_score']>=.9 for r in unknown))
    if families and all(len(outcomes)==1 for outcomes in families.values()):
        summary['one_sided_95_wilson_lower']=lower(top1,len(known))
    for key in ('hits','truth','proposed','complete','mask_hits','annotated_masks'):
        summary['shape_'+key]=sum(r[key] for r in placements)
    summary['shape_scenes']=len(placements)
    return dict(summary=summary,search=results,shapes=placements,by_shape_hits_truth_proposals=dict(counts),
                development_families_declared=len(development),development_images_checked=len(development_images),
                near_development_images_to_review=warnings)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--wordmark-model-dir',type=Path)
    a=p.parse_args()
    report=evaluate(a.manifest,a.model_dir,a.wordmark_model_dir)
    a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report['summary'],ensure_ascii=False))
