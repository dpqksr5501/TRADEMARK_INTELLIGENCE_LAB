"""Frozen retrieval recipe: measure true variants, icon-only queries and absent brands separately."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ml.retrieval.vision import DinoEncoder
from ml.retrieval.wordmarks import WordmarkReader, wordmark_score
from scripts.benchmark_module_search import real

def case_group(work):
    root=work/'module-study/cncf'
    rows=json.loads((root/'manifest.json').read_text())
    for r in rows:
        with Image.open(root/r['file']) as im: r['image']=im.convert('RGB')
    return [r for r in rows if r['role']=='gallery'],[r for r in rows if r['role']!='gallery']

def korean(work):
    # Unseen text identities and glyph artwork, mirrored layouts and an independently selected font pair.
    folder=work/'module-study/mdi'
    ref_font=ImageFont.truetype('C:/Windows/Fonts/gulim.ttc',40,index=0)
    query_font=ImageFont.truetype('C:/Windows/Fonts/batang.ttc',40,index=2)
    refs,queries=[],[]
    for i,kind in enumerate(('ring','diamond','triangle','cross','bars','star')):
        mask=Image.open(folder/(kind+'.png')).convert('L')
        for j,name in enumerate(('가람','나람','누리','우리','보람','사람')):
            for tested,out in ((False,refs),(True,queries)):
                canvas=Image.new('RGB',(231,104),'#f4f4ef' if tested else 'white')
                icon=mask.resize((57,57)).rotate(-18 if tested else 0,Image.Resampling.BICUBIC)
                canvas.paste('#3a3d52',(158,22) if tested else (12,17),icon)
                ImageDraw.Draw(canvas).text((13,27) if tested else (94,21),name,font=query_font if tested else ref_font,fill='#242b37')
                key=f'{kind}-{j}'
                out.append(dict(id=key+('-new' if tested else '-ref'),key=key,name=name,image=canvas,
                                variant='unseen-korean',role='query' if tested else 'gallery',
                                pixels=sha256(canvas.tobytes()).hexdigest()))
    return refs,queries

def assess(encoder,reader,refs,queries):
    base=np.stack([encoder.embed([r['image']])[0] for r in refs])
    padded=np.stack([encoder.wordmark_vector(r['image']) for r in refs])
    ref_ids=[r.get('key',r['name']) for r in refs]
    gallery_hashes={r['pixels'] for r in refs}
    output=[]
    for q in queries:
        start=perf_counter()
        prior=base@encoder.embed([q['image']])[0]
        now=perf_counter()
        visual=padded@encoder.wordmark_vector(q['image'])
        words=reader.read(q['image'])
        combined=np.array([wordmark_score(float(v),words,r['name']) for r,v in zip(refs,visual)])
        expected=q.get('key',q['name'])
        i=ref_ids.index(expected) if expected in ref_ids else None
        evidence={}
        for method,scores in [('before',prior),('whole',visual),('selected',combined)]:
            first=int(np.argmax(scores))
            evidence[method]=dict(rank=int((scores>=scores[i]-1e-7).sum()) if i is not None else None,
                                  top=refs[first]['id'],score=round(float(scores[first]),5))
        output.append(dict(**{k:v for k,v in q.items() if k!='image'},words=words,methods=evidence,
                           identical_pixels=q['pixels'] in gallery_hashes,baseline_ms=round(1000*(now-start),1),
                           selected_ms=round(1000*(perf_counter()-now),1)))
    summary={}
    for variant in dict.fromkeys(q['variant'] for q in output if q['role']!='absent'):
        samples=[q for q in output if q['role']!='absent' and q['variant']==variant]
        summary[variant]={'queries':len(samples),'same_pixels':sum(r['identical_pixels'] for r in samples)}
        for method in ('before','whole','selected'):
            res=[r['methods'][method] for r in samples]
            summary[variant][method]=dict(top1=sum(r['rank']==1 for r in res),top5=sum(r['rank']<=5 for r in res),
                score_ge_090=sum(r['score']>=.90 for r in res),
                correct_ge_090=sum(r['score']>=.90 and r['rank']==1 for r in res))
    unknown=[r for r in output if r['role']=='absent']
    if unknown:
        summary['absent']={'queries':len(unknown),'score_ge_090':sum(r['methods']['selected']['score']>=.9 for r in unknown)}
    return dict(summary=summary,gallery=[{k:v for k,v in r.items() if k!='image'} for r in refs],queries=output)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    engine=DinoEncoder(args.work/'models/dinov2-small')
    reader=WordmarkReader(args.work/'module-study/models')
    reports={}
    for label,loader in [('korean',korean),('cncf',case_group)]:
        refs,qs=loader(args.work)
        reports[label]=assess(engine,reader,refs,qs)
        print(label,reports[label]['summary'],flush=True)
    args.output.write_text(json.dumps(reports,indent=2,ensure_ascii=False),encoding='utf8')
