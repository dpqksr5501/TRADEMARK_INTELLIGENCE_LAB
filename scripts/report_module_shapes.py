"""Select thresholds on the development families, then evaluate identical held-out images."""
from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
from scripts.benchmark_mono_shapes import hits
from scripts.benchmark_object_regions import iou


def metrics(rows):
    counts, correct = Counter(), Counter()
    n = proposed = matched = negative_proposals = 0
    elapsed = []
    for r in rows:
        truth = [(name,box,None) for name,box in r['truth']]
        preds = r['pred']
        count = hits(truth,preds,'box')
        n += len(truth)
        proposed += len(preds)
        matched += count
        if not truth:
            negative_proposals += len(preds)
        for name in {t[0] for t in truth}:
            local=[t for t in truth if t[0]==name]
            counts[name]+=len(local)
            correct[name]+=hits(local,preds,'box')
        elapsed.append(r['ms'])
    return dict(scenes=len(rows),truth=n,hits=matched,pred=proposed,negative_proposals=negative_proposals,
                f1=round(2*matched/max(1,proposed+n),4),
                classes={name:[correct[name],counts[name]] for name in sorted(counts)},
                p50_ms=round(float(np.median(elapsed)),2),p95_ms=round(float(np.percentile(elapsed,95)),2),
                process_peak_mib=max(r['peak_mib'] for r in rows))


def filter_rows(rows, threshold):
    return [dict(r,pred=[p for p in r['pred'] if p.get('score',1)>=threshold]) for r in rows]


def calibrate(rows):
    dev=[r for r in rows if r['group'].startswith('development')]
    records=[]
    for t in (.03,.05,.08,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,.95,.99,1.0):
        m=metrics(filter_rows(dev,t))
        records.append(dict(threshold=t,**{k:m[k] for k in ('hits','pred','negative_proposals','f1')}))
    admissible=[r for r in records if r['negative_proposals']<=2]
    return max(admissible or records, key=lambda r:(r['f1'],r['threshold']))['threshold'], records


def run(src,dest):
    sets={}
    calibration={}
    ref=None
    for method in ('before','geometry','omdet','owl'):
        path=src/(method+'.jsonl')
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        ids=[(r['group'],r['id'],r['pixels'],r['truth']) for r in rows]
        if ref is None: ref=ids
        if ids!=ref or len(ids)!=158:raise ValueError('Unpaired or incomplete evaluation: '+method)
        if method in ('omdet','owl'):
            t,cal=calibrate(rows)
            free_threshold=max(cal,key=lambda item:(item['f1'],item['threshold']))['threshold']
            permissive=filter_rows(rows,free_threshold)
            calibration[method]=dict(threshold=t,development_sweep=cal,
                unconstrained_threshold=free_threshold,
                unconstrained_holdout=metrics([r for r in permissive if r['group']=='holdout']),
                unconstrained_negatives=metrics([r for r in permissive if r['group']=='holdout-negative']))
            rows=filter_rows(rows,t)
        sets[method]=rows
    for method in ('omdet','owl'):
        merged=[]
        for base,nn in zip(sets['geometry'],sets[method],strict=True):
            if base['pred']:
                merged.append(base)
            else:
                merged.append(dict(nn,ms=base['ms']+nn['ms']))
        sets['empty_then_'+method]=merged
    summary={}
    for method,rows in sets.items():
        summary[method]={g:metrics([r for r in rows if r['group']==g]) for g in dict.fromkeys(r['group'] for r in rows)}
        summary[method]['holdout_all']=metrics([r for r in rows if r['group'].startswith('holdout')])
    evidence=[dict(group=r['group'],id=r['id'],pixels=r['pixels'],truth=r['truth'],
                   predictions={m:rs[i]['pred'] for m,rs in sets.items() if not m.startswith('empty_then')})
              for i,r in enumerate(sets['before'])]
    native_rows=[json.loads(line) for line in (src/'owl-native.jsonl').read_text().splitlines()]
    originals={(r['group'],r['id']):r['pixels'] for r in sets['before']}
    if len(native_rows)!=24 or any(originals[r['group'],r['id']]!=r['pixels'] for r in native_rows):
        raise ValueError('OWLv2 native-resolution subset does not match the recorded inputs.')
    native_threshold,sweep=calibrate(native_rows)
    native_free=max(sweep,key=lambda r:(r['f1'],r['threshold']))['threshold']
    native={}
    for t in (native_threshold,native_free):
        ns=filter_rows(native_rows,t)
        native[str(t)]={g:metrics([r for r in ns if r['group']==g]) for g in dict.fromkeys(r['group'] for r in ns)}
    dest.write_text(json.dumps(dict(calibration=calibration,summary=summary,owl_native_subset={
        'size':960,'n':24,'threshold':native_threshold,'unconstrained_threshold':native_free,'results':native},
        scenes=evidence),ensure_ascii=False,separators=(',',':')),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.source,args.output)
