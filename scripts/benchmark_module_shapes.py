"""Pair fitted geometry, named prompts and image exemplars on independent icon families."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from PIL import Image
from ml.datasets.fixtures import SHAPES
from scripts.benchmark_mono_shapes import ICONS, TABLER, independent, negatives, originals
from scripts.benchmark_object_regions import iou
from scripts.prepare_revision_eval import PHOSPHOR
from scripts.benchmark_revision_objects import peak_mib

FRESH = dict.fromkeys((*SHAPES, 'heart','fish','bulb'))
PROMPTS = {'triangle':'triangle', 'ring':'circular ring', 'cross':'plus sign',
           'diamond':'diamond shape', 'bars':'three parallel bars', 'star':'five-pointed star'}


def scenes(work):
    yield from (('original', *r) for r in originals())
    for family, directory, mapping, seed in (
        ('development',work/'mono-eval-tabler', TABLER, 74029),
        ('phosphor',work/'revision-eval/phosphor', PHOSPHOR, 314179),
        ('holdout',work/'module-study/fontawesome', FRESH, 268357)):
        for suffix, generator in (('',independent(directory,mapping,seed)),
                                  ('-mixed',independent(directory,mapping,seed+1,mixed=True)),
                                  ('-negative',negatives(directory,mapping))):
            if family=='phosphor' and suffix: continue
            yield from ((family+suffix,*r) for r in generator)


def neural(name,work,size):
    import torch
    from transformers import AutoProcessor, OmDetTurboForObjectDetection, Owlv2ForObjectDetection
    torch.set_num_threads(2)
    path=work/'module-study/models'/name
    labels=list(SHAPES)
    if name=='omdet':
        from transformers import CLIPTokenizer, DetrImageProcessor, OmDetTurboConfig, OmDetTurboProcessor
        config_data=json.loads((path/'config.json').read_text())
        options=config_data.pop('backbone_kwargs')
        config_data['backbone_config']={'model_type':'timm_backbone','backbone':config_data.pop('backbone'),**options}
        config=OmDetTurboConfig.from_dict(config_data)
        processor=OmDetTurboProcessor(DetrImageProcessor.from_pretrained(path,local_files_only=True),
                                     CLIPTokenizer.from_pretrained(path,local_files_only=True))
        model=OmDetTurboForObjectDetection.from_pretrained(path,config=config,local_files_only=True).eval()
        prompts=[PROMPTS[n] for n in labels]
        def detect(im):
            args=processor(images=im,text=prompts,return_tensors='pt')
            with torch.inference_mode():
                output=model(**args)
            detections=processor.post_process_grounded_object_detection(output,threshold=.005,
                nms_threshold=.45,target_sizes=[im.size[::-1]],max_num_det=40)[0]
            return [dict(box=b.tolist(),label=labels[idx],score=float(score)) for b,idx,score in
                    zip(detections['boxes'],detections['labels'],detections['scores'])]
        return detect
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=Owlv2ForObjectDetection.from_pretrained(path,local_files_only=True).eval()
    def features(im):
        pixels=processor.image_processor(images=[im],size={'height':size,'width':size},return_tensors='pt')['pixel_values']
        grid=model.image_embedder(pixels,interpolate_pos_encoding=True)[0]
        return grid,grid.flatten(1,2)
    references=[]
    for label in labels:
        mask=Image.open(work/'mono-eval-bootstrap'/(label+'.png')).convert('L')
        mask.thumbnail((104,104))
        im=Image.new('RGB',(128,128),'white')
        im.paste('#172128',((128-mask.width)//2,(128-mask.height)//2),mask)
        with torch.inference_mode():
            grid,flat=features(im)
            references.append(model.embed_image_query(flat,grid,True)[0])
    queries=torch.cat(references,dim=1)
    def detect(im):
        with torch.inference_mode():
            grid,flat=features(im)
            scores,ids=model.class_predictor(flat,queries)[0][0].sigmoid().max(dim=-1)
            boxes=model.box_predictor(flat,grid,True)[0]
        candidates=[]
        for index in scores.argsort(descending=True)[:160].tolist():
            score=float(scores[index])
            if score<.005: break
            cx,cy,w,h=(boxes[index]*max(im.size)).tolist()
            box=[max(0,cx-w/2),max(0,cy-h/2),min(im.width,cx+w/2),min(im.height,cy+h/2)]
            label=labels[int(ids[index])]
            if box[2]<=box[0] or box[3]<=box[1]: continue
            if any(p['label']==label and iou(p['box'],box)>.45 for p in candidates): continue
            candidates.append(dict(box=box,label=label,score=score))
            if len(candidates)==40: break
        return candidates
    return detect


def main():
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('method',choices=['before','geometry','omdet','owl'])
    p.add_argument('output',type=Path)
    p.add_argument('--size',type=int,default=480)
    p.add_argument('--groups',nargs='+')
    p.add_argument('--per-group',type=int)
    args=p.parse_args()
    work=args.work.resolve()
    proc=psutil.Process()
    if args.method in ('omdet','owl'):
        detector=neural(args.method,work,args.size)
    else:
        from ml.detection.mono_shapes import fit_shapes
        detector=(lambda image:fit_shapes(image,recover_outlines=False,contour_aware=False)) if args.method=='before' else fit_shapes
    with args.output.open('w',encoding='utf8') as stream:
        seen={}
        for group,key,im,truth in scenes(work):
            if args.groups and group not in args.groups: continue
            seen[group]=seen.get(group,0)+1
            if args.per_group and seen[group]>args.per_group: continue
            start=perf_counter()
            output=detector(im)
            ms=(perf_counter()-start)*1000
            row=dict(group=group,id=key,pixels=sha256(im.tobytes()).hexdigest(),
                     truth=[(n,b) for n,b,_ in truth],
                     pred=[{k:v for k,v in p.items() if k!='silhouette'} for p in output],
                     ms=round(ms,2),peak_mib=round(peak_mib(proc),1))
            stream.write(json.dumps(row)+'\n')
            stream.flush()

if __name__=='__main__': main()
