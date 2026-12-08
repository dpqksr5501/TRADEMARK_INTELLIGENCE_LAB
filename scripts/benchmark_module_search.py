"""Compare OCR, full-image retrieval, shared patches, and late fusion on held-out wordmarks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ml.retrieval.vision import DinoEncoder, unit_rows
from ml.retrieval.wordmarks import WordmarkReader, name_match, word_key, wordmark_score
from scripts.benchmark_mono_shapes import ICONS
from scripts.report_revision_eval import json_file


def names(rows):
    return list(dict.fromkeys(r['name'] for r in rows))


def real(work):
    rows=[]
    seen=set()
    for folder in ('brands','extra-brands'):
        root=work/'module-study'/folder
        for item in json_file(root/'manifest.json'):
            with Image.open(root/item['file']) as src:
                image=src.convert('RGB')
            signature=(item['name'],item['pixels'])
            if signature in seen: continue
            seen.add(signature)
            rows.append(dict(**item,id=folder+'/'+item['file'],image=image))
    # Keep all genuine alternative versions, one gallery record per brand (first in fixed manifest).
    refs={}
    for r in rows:
        if r['role']=='gallery' and r['name'] not in refs:
            refs[r['name']]=r
    gallery=list(refs.values())
    query=[r for r in rows if r['role']=='query' and r['name'] in refs]
    return gallery,query


def composites(work):
    gallery,query=[],[]
    for i,label in enumerate(('ring','diamond','star','cross','triangle','bars')):
        shape=Image.open(work/'mono-eval-bootstrap'/(label+'.png')).convert('L')
        for j,name in enumerate(('모아','모야','다온','라온')):
            for view,group in enumerate((gallery,query)):
                im=Image.new('RGB',(250,100),'#fffdfa' if view else 'white')
                icon=shape.resize((64,64)).rotate(12*view,Image.Resampling.BICUBIC)
                x,y=(14,18) if not view else (152,16)
                im.paste('#263445' if not view else '#2a474d',(x,y),icon)
                font=ImageFont.truetype('C:/Windows/Fonts/'+('batang.ttc' if view else 'malgunbd.ttf'),46)
                ImageDraw.Draw(im).text((16 if view else 98,17),name,font=font,fill='#172029')
                code=f'pair-{i}-{j}'
                group.append(dict(id=code+('-query' if view else '-ref'),name=name,key=code,image=im))
    return gallery,query


def describe(image, encoder):
    # Preserve the complete design in the 224 center crop and get local and global features in one pass.
    side=round(max(image.size)*256/220)
    canvas=Image.new('RGB',(side,side),'white')
    canvas.paste(image,((side-image.width)//2,(side-image.height)//2))
    tokens=encoder._forward([canvas])[0]
    patch=unit_rows(tokens[1:])
    paper=np.asarray(canvas.resize((256,256)).crop((16,16,240,240)).convert('L'))
    occupancy=(paper<221).reshape(16,14,16,14).mean(axis=(1,3)).reshape(-1)
    keep=np.flatnonzero(occupancy>.07)
    # Bound storage and second-stage work.
    if len(keep)>48: keep=keep[np.argsort(-occupancy[keep],kind='stable')[:48]]
    return unit_rows(tokens[:1])[0],patch[keep]


def main(work,destination):
    from scripts.benchmark_revision_objects import peak_mib
    import psutil
    encoder=DinoEncoder(work/'models/dinov2-small')
    ocr=WordmarkReader(work/'module-study/models')
    process=psutil.Process()
    report={}
    for corpus,loader in [('brands',real),('composites',composites)]:
        gallery,queries=loader(work)
        vectors={}
        timing=[]
        for r in gallery+queries:
            tick=perf_counter()
            raw=encoder.embed([r['image']])[0]
            t1=perf_counter()
            full,patch=describe(r['image'],encoder)
            t2=perf_counter()
            words=ocr.read(r['image']) if r in queries else []
            timing.append([1000*(t1-tick),1000*(t2-t1),1000*(perf_counter()-t2) if r in queries else None])
            vectors[r['id']]=(raw,full,patch,words)
        outputs=[]
        for q in queries:
            raw,full,patch,words=vectors[q['id']]
            scores={m:[] for m in ('visual','whole','shared','ocr','hybrid','whole_hybrid','shared_hybrid')}
            for g in gallery:
                v,f,p,_=vectors[g['id']]
                cosine=float(raw@v)
                padded_score=float(full@f)
                combined=padded_score
                if len(patch) and len(p):
                    similarities=patch@p.T
                    combined=.45*padded_score+.55*float((similarities.max(0).mean()+similarities.max(1).mean())/2)
                lex=name_match(words,g['name'])
                for m,value in zip(scores,(cosine,padded_score,combined,lex,wordmark_score(cosine,words,g['name']),
                                           wordmark_score(padded_score,words,g['name']),wordmark_score(combined,words,g['name']))):
                    scores[m].append(value)
            evidence={}
            for m,vals in scores.items():
                gold=next(i for i,g in enumerate(gallery) if g.get('key',g['name'])==q.get('key',q['name']))
                # Conservative rank gives no free hit to tied names or an abstaining OCR reader.
                rank=sum(v>=vals[gold]-1e-7 for v in vals)
                best=np.argmax(vals)
                evidence[m]=dict(rank=rank,top=gallery[best]['id'] if max(vals)>0 else None,
                                 score=round(float(max(vals)),4))
            outputs.append(dict(query=q['id'],expected=q.get('key',q['name']),name=q['name'],words=words,
                                has_name=any(word_key(w['text'])==word_key(q['name']) for w in words),methods=evidence))
        report[corpus]=dict(gallery=[{k:v for k,v in r.items() if k!='image'} for r in gallery],
            sources=[{k:v for k,v in q.items() if k!='image'} for q in queries],queries=outputs,
            metrics={m:{f'top{k}':sum(r['methods'][m]['rank']<=k for r in outputs) for k in (1,3,5)} for m in scores},
            p50_ms=[round(float(np.median([a[i] for a in timing if a[i] is not None])),2) for i in range(3)],
            peak_mib=round(peak_mib(process),1))
        print(corpus,len(gallery),len(queries),report[corpus]['metrics'],flush=True)
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.work.resolve(),args.output)
