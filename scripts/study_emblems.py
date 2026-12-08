"""Compare representation choices with fixed scoring and a disjoint final cohort."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from ml.retrieval.vision import DinoEncoder
from ml.retrieval.wordmarks import WordmarkReader, emblem_box, paired_words, name_match, compare_wordmarks, select_emblem
from scripts.benchmark_module_search import real,composites
from scripts.confirm_wordmarks import korean

METHODS=('whole','emblem','paired','both')
def catalog(work,name):
    root=work/'module-study'/name
    rows=json.loads((root/'manifest.json').read_text())
    for row in rows:
        with Image.open(root/row['file']) as image: row['image']=image.convert('RGB')
    return [r for r in rows if r['role']=='gallery'], [r for r in rows if r['role']!='gallery']

def pack(row,encoder,reader,revised=False):
    im=row['image']
    full=encoder.wordmark_vector(im)
    words=reader.read(im)
    box=select_emblem(im,words) if revised else emblem_box(im)
    part=full if not box or box==(0,0,*im.size) else encoder.wordmark_vector(im.crop(box))
    return full,part,words,box

def evaluate(refs,qs,encoder,reader,cache,*,revised=False):
    def describe(r):
        record=r.get('pixels') or sha256(r['image'].tobytes()).hexdigest()
        if record not in cache: cache[record]=pack(r,encoder,reader,revised)
        return cache[record]
    gallery=[describe(r) for r in refs]
    ref_ids=[r.get('key',r['name']) for r in refs]
    results=[]
    for q in qs:
        expected=q.get('key',q['name'])
        gold=ref_ids.index(expected) if expected in ref_ids else None
        orig,emblem,words,query_box=describe(q)
        scores={m:[] for m in METHODS}
        for row,(f,e,stored,box) in zip(refs,gallery):
            visual=float(np.clip(orig@f,-1,1))
            symbol=max(visual,float(np.clip(emblem@e,-1,1))-.03) if box and query_box else visual
            registered=name_match(words,row['name'])
            dual=max(registered,paired_words(words,stored))
            for m,v,t in [('whole',visual,registered),('emblem',symbol,registered),('paired',visual,dual),('both',symbol,dual)]:
                scores[m].append(v+.7*t*(1-v) if t>=.65 else v)
            live = compare_wordmarks((orig, emblem if query_box else None, words),
                                     (f, e if box else None, stored), row['name'])
            if abs(live-scores['both'][-1])>1e-6:
                raise AssertionError('Live ranking diverges from the frozen experimental recipe.')
        methods={}
        for m,vals in scores.items():
            first=int(np.argmax(vals))
            methods[m]=dict(rank=sum(v>=vals[gold]-1e-7 for v in vals) if gold is not None else None,
                            top=refs[first]['id'],score=round(vals[first],5))
        results.append(dict(id=q['id'],name=q['name'],variant=q.get('variant','wordmark'),words=words,box=query_box,
                            exact_gallery_pixels=any(q.get('pixels','q')==r.get('pixels','g') for r in refs),methods=methods,
                            absent=gold is None))
    summary={}
    for variant in dict.fromkeys(r['variant'] for r in results if not r['absent']):
        samples=[r for r in results if r['variant']==variant and not r['absent'] and not r['exact_gallery_pixels']]
        summary[variant]=stats(samples)
    absent=[r for r in results if r['absent']]
    if absent: summary['absent']={m:sum(r['methods'][m]['score']>=.90 for r in absent) for m in METHODS}|{'n':len(absent)}
    return dict(summary=summary,queries=results,gallery=[r['id'] for r in refs],
                sources=[{k:v for k,v in r.items() if k!='image'} for r in refs+qs if r.get('source')])
def stats(samples):
    return {m:dict(top1=sum(r['methods'][m]['rank']==1 for r in samples),top5=sum(r['methods'][m]['rank']<=5 for r in samples)) for m in METHODS}|{'n':len(samples)}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--confirm',action='store_true')
    p.add_argument('--catalog', help='Evaluate this prepared manifest under module-study/.')
    p.add_argument('--revised', action='store_true', help='Use OCR-aware emblem selection.')
    a=p.parse_args()
    encoder=DinoEncoder(a.work/'models/dinov2-small')
    reader=WordmarkReader(a.work/'module-study/models')
    sources=[('cncf-final',lambda w:catalog(w,'cncf-final'))] if a.confirm else [('cncf',lambda w:catalog(w,'cncf')),('brands',real),('composites',composites),('korean',korean)]
    if a.catalog:
        sources=[(a.catalog, lambda w: catalog(w,a.catalog))]
    reports={}
    cache={}
    for name,loader in sources:
        reports[name]=evaluate(*loader(a.work),encoder,reader,cache,revised=a.revised)
        print(name,reports[name]['summary'],flush=True)
    a.output.write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf8')
