"""Train a small center detector on generated geometry and Bootstrap silhouettes. CPU research candidate."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from ml.datasets.fixtures import SHAPES
from scripts.benchmark_mono_shapes import ICONS, independent, negatives
from scripts.benchmark_module_shapes import FRESH, scenes
from scripts.benchmark_object_regions import shape_mask, iou
from scripts.report_module_shapes import calibrate, filter_rows, metrics

SIDE, GRID = 96, 24
SEED = 490213

class Centers(nn.Module):
    def __init__(self):
        super().__init__()
        channels = 40
        layers=[]
        for i,(before,after,stride,dilation) in enumerate([(1,20,2,1),(20,32,2,1),(32,channels,1,1),
                (channels,channels,1,2),(channels,channels,1,3),(channels,channels,1,1)]):
            layers.extend([nn.Conv2d(before,after,3,stride=stride,padding=dilation,dilation=dilation,bias=False),
                           nn.BatchNorm2d(after),nn.ReLU()])
        self.body=nn.Sequential(*layers)
        self.heat=nn.Conv2d(channels,6,1)
        self.box=nn.Conv2d(channels,24,1)
        nn.init.constant_(self.heat.bias,-3.5)
    def forward(self, x):
        shared=self.body(x)
        return self.heat(shared),self.box(shared).reshape(-1,6,4,GRID,GRID).sigmoid()

def variations(work,rng):
    bank=[]
    for name in ICONS:
        base=Image.open(work/'mono-eval-bootstrap'/(name+'.png')).convert('L')
        variants=[base]
        if name in SHAPES:
            original=shape_mask(name,100,0)
            variants.append(original.crop(original.getbbox()))
        options=[]
        for _ in range(224):
            raw=np.array(variants[rng.integers(len(variants))])
            w=int(rng.integers(17,42))
            h=max(6,min(51,round(w*raw.shape[0]/raw.shape[1]*rng.uniform(.7,1.35))))
            mask=cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
            pad=math.ceil(math.hypot(w,h))
            mat=cv2.getRotationMatrix2D((w/2,h/2),rng.uniform(-43,43)+(90 if name=='bars' and rng.random()<.25 else 0),1)
            mat[:,2]+=[(pad-w)/2,(pad-h)/2]
            mask=cv2.warpAffine(mask,mat,(pad,pad))
            kernel=np.ones((2,2),np.uint8)
            thick=rng.random()
            if thick<.17: mask=cv2.dilate(mask,kernel)
            elif thick>.85: mask=cv2.erode(mask,kernel)
            x,y,w,h=cv2.boundingRect((mask>100).astype(np.uint8))
            if w and h: options.append(mask[y:y+h,x:x+w].copy())
        bank.append(options)
    return bank

def batch(bank,rng,n):
    pixels=np.zeros((n,1,SIDE,SIDE),np.float32)
    heat=np.zeros((n,6,GRID,GRID),np.float32)
    boxes=np.zeros((n,6,4,GRID,GRID),np.float32)
    offsets=np.arange(-2,3)
    gaussian=np.exp(-(offsets[:,None]**2+offsets**2)/1.55)
    for b in range(n):
        count=rng.choice([0,1,2,3,4,5],p=[.03,.16,.24,.31,.23,.03])
        cx,cy=rng.uniform(35,61,2)
        phase=rng.uniform(-math.pi,math.pi)
        for j in range(count):
            label=rng.integers(6) if rng.random()>.14 else rng.integers(6,len(bank))
            glyph=bank[label][rng.integers(len(bank[label]))]
            h,w=glyph.shape
            angle=phase+2*math.pi*j/count+rng.uniform(-.35,.35)
            r=rng.uniform(3,18)
            x=int(np.clip(cx+math.cos(angle)*r-w/2,1,SIDE-w-1))
            y=int(np.clip(cy+math.sin(angle)*r-h/2,1,SIDE-h-1))
            region=pixels[b,0,y:y+h,x:x+w]
            np.maximum(region,glyph/255.,out=region)
            if label>=6: continue
            gx,gy=(x+w/2)/4,(y+h/2)/4
            ix,iy=int(gx),int(gy)
            l,t,rgt,bt=max(0,ix-2),max(0,iy-2),min(GRID,ix+3),min(GRID,iy+3)
            heatmap=heat[b,label,t:bt,l:rgt]
            np.maximum(heatmap,gaussian[t-iy+2:bt-iy+2,l-ix+2:rgt-ix+2],out=heatmap)
            boxes[b,label,:,iy,ix]=[gx-ix,gy-iy,w/SIDE,h/SIDE]
    return tuple(torch.from_numpy(v) for v in (pixels,heat,boxes))

def train(work,output,steps):
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net=Centers()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00025)
    bank=variations(work,rng)
    for step in range(steps):
        x,y,boxes=batch(bank,rng,16)
        logits,extent=net(x)
        p=logits.sigmoid().clamp(1e-5,1-1e-5)
        pos=(y==1)
        heat=-(pos*(1-p).square()*p.log() + (~pos)*(1-y).pow(4)*p.square()*torch.log1p(-p)).sum()/pos.sum().clamp_min(1)
        loc=((extent-boxes).abs()*pos[:,:,None]).sum()/pos.sum().clamp_min(1)
        loss=heat+4*loc
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (step+1)%100==0:print(step+1,round(float(loss.detach()),3),flush=True)
    torch.save(net.state_dict(),output)

def detect(net,image):
    rgb=np.asarray(image.convert('RGB')).astype(np.float32)
    border=np.median(np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1])),axis=0)
    alpha=np.abs(rgb-border).max(axis=2)
    alpha/=max(1,alpha.max())
    x=torch.from_numpy(cv2.resize(alpha,(SIDE,SIDE),interpolation=cv2.INTER_AREA))[None,None]
    with torch.inference_mode():
        logits,reg=net(x)
        p=logits.sigmoid()
        peaks=p*(p==F.max_pool2d(p,3,1,1))
        scores,indices=peaks.flatten().topk(30)
    proposals=[]
    for score,index in zip(scores.tolist(),indices.tolist()):
        if score<.02: break
        label,cell=divmod(index,GRID*GRID)
        row,col=divmod(cell,GRID)
        dx,dy,w,h=reg[0,label,:,row,col].tolist()
        cx,cy=(col+dx)/GRID,(row+dy)/GRID
        box=[max(0,(cx-w/2)*image.width),max(0,(cy-h/2)*image.height),
             min(image.width,(cx+w/2)*image.width),min(image.height,(cy+h/2)*image.height)]
        if not any(t['label']==SHAPES[label] and iou(box,t['box'])>.55 for t in proposals):
            proposals.append(dict(label=SHAPES[label],box=box,score=score))
    return proposals

def evaluate(work,checkpoint,output):
    from ml.detection.mono_shapes import fit_shapes
    from scripts.benchmark_revision_objects import peak_mib
    import psutil
    process = psutil.Process()
    net=Centers().eval()
    net.load_state_dict(torch.load(checkpoint,weights_only=True))
    old_rows=[json.loads(l) for l in (work/'module-study/geometry.jsonl').read_text().splitlines()]
    old={(r['group'],r['id']):r for r in old_rows}
    samples=list(scenes(work))
    mdi=work/'module-study/mdi'
    for group,group_samples in [('confirm',independent(mdi,FRESH,872111)),('confirm-mixed',independent(mdi,FRESH,872112,mixed=True)),('confirm-negative',negatives(mdi,FRESH))]:
        samples.extend((group,*s) for s in group_samples)
    rows=[]
    reference=[]
    for group,key,image,truth in samples:
        t=perf_counter()
        pred=detect(net,image)
        record=dict(group=group,id=key,truth=[(n,b) for n,b,_ in truth],pred=pred,
                    ms=(perf_counter()-t)*1000,peak_mib=round(peak_mib(process),1),pixels=sha256(image.tobytes()).hexdigest())
        rows.append(record)
        if (group,key) in old:
            ref=old[group,key]
            assert ref['pixels']==record['pixels']
        else:
            t=perf_counter()
            proposed=[{k:v for k,v in r.items() if k!='silhouette'} for r in fit_shapes(image)]
            ref=dict(record,pred=proposed,ms=(perf_counter()-t)*1000,peak_mib=round(peak_mib(process),1))
        reference.append(ref)
    threshold,sweep=calibrate(rows)
    methods={'geometry':reference,'cnn':filter_rows(rows,threshold)}
    # Lock all thresholds on Tabler. Select a method there only.
    for t in (.2,.3,.4,.5,.6,.7,.8,.9):
        fused=[]
        for geom,learned in zip(reference,filter_rows(rows,t),strict=True):
            pred=list(geom['pred'])
            for item in learned['pred']:
                if all(other['label']!=item['label'] or iou(item['box'],other['box'])<.45 for other in pred):
                    pred.append(item)
            fused.append(dict(learned,pred=pred,ms=geom['ms']+learned['ms'],
                              peak_mib=max(geom['peak_mib'],learned['peak_mib'])))
        methods[f'fused-{t}']=fused
    def dev(r):return r['group'].startswith('development')
    dev_metrics={m:metrics([r for r in rs if dev(r)]) for m,rs in methods.items()}
    choice=max((m for m in methods if dev_metrics[m]['negative_proposals']<=2),key=lambda m:dev_metrics[m]['f1'])
    proof={}
    for group in dict.fromkeys(x['group'] for x in rows):
        proof[group]={m:metrics([r for r in rs if r['group']==group]) for m,rs in methods.items() if m in ('geometry','cnn',choice)}
    output.write_text(json.dumps(dict(seed=SEED,sha256=sha256(checkpoint.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in net.parameters()),threshold=threshold,development=dev_metrics,choice=choice,results=proof,
        confirm_predictions=[dict(id=r['id'],group=r['group'],pixels=r['pixels'],truth=r['truth'],pred=r['pred']) for r in methods[choice] if r['group'].startswith('confirm')]),separators=(',',':')),encoding='utf8')
    print('development choice',choice,'confirm',proof['confirm'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('work',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.action=='train': train(args.work,args.checkpoint,args.steps)
    else: evaluate(args.work,args.checkpoint,args.output)
