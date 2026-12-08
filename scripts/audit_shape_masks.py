"""One-to-one placement, amodal mask agreement and shared-ink error slices on the frozen MDI family."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ml.detection.mono_shapes import fit_shapes
from scripts.benchmark_module_shapes import FRESH
from scripts.benchmark_mono_shapes import independent, negatives
from scripts.benchmark_object_regions import iou

def fit(truth,pred,mask=False):
    scores=np.zeros((len(truth),len(pred)))
    for t,(label,box,actual) in enumerate(truth):
        a=np.asarray(actual)>=128
        for i,p in enumerate(pred):
            if p['label']!=label: continue
            if not mask: scores[t,i]=iou(box,p['box']); continue
            x,y,r,b=p['box']
            canvas=Image.new('1',actual.size)
            canvas.paste(p['silhouette'].resize((r-x,b-y),Image.Resampling.NEAREST).convert('1'),(x,y))
            other=np.asarray(canvas)
            scores[t,i]=(a&other).sum()/max(1,(a|other).sum())
    rows,cols=linear_sum_assignment((scores>=.5)*100+scores,maximize=True)
    return {r for r,c in zip(rows,cols) if scores[r,c]>=.5}

def audit(root,dest):
    shapes=[]
    for group,samples in [('known',independent(root,FRESH,872111)),('mixed',independent(root,FRESH,872112,mixed=True)),
                          ('negative',negatives(root,FRESH))]:
        for key,image,truth in samples:
            pred=fit_shapes(image)
            boxes=fit(truth,pred)
            masks=fit(truth,pred,True)
            objects=[]
            for i,(label,box,mask) in enumerate(truth):
                ink=np.asarray(mask)>=128
                neighbors=[np.asarray(t[2])>=128 for j,t in enumerate(truth) if i!=j]
                shared=(ink & np.logical_or.reduce(neighbors)).sum()/max(1,ink.sum()) if neighbors else 0.
                objects.append(dict(label=label,shared=round(float(shared),4),known_box=i in boxes,amodal_mask=i in masks))
            shapes.append(dict(group=group,id=key,pixels=sha256(image.tobytes()).hexdigest(),objects=objects,proposed=len(pred)))
    summary={}
    for group in ('known','mixed','negative'):
        rows=[r for r in shapes if r['group']==group]
        items=[o for r in rows for o in r['objects']]
        summary[group]=dict(truth=len(items),hits=sum(i['known_box'] for i in items),masks=sum(i['amodal_mask'] for i in items),
                            predicted=sum(r['proposed'] for r in rows),scenes=len(rows),fully_correct=sum(
                                all(o['known_box'] for o in r['objects']) and len(r['objects'])==r['proposed'] for r in rows))
        if group=='known':
            for low,high in [(0,.25),(.25,.5),(.5,1.01)]:
                subset=[i for i in items if low<=i['shared']<high]
                summary[group][str(low)]=[len(subset),sum(i['known_box'] for i in subset),sum(i['amodal_mask'] for i in subset)]
    dest.write_text(json.dumps(dict(summary=summary,rows=shapes),separators=(',',':')))
    print(summary)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mdi',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    audit(args.mdi,args.output)
