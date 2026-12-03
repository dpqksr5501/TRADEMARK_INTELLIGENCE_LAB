"""Check cohort isolation and summarize what the frozen retrieval and placement systems establish."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def lower(hits,total):
    z=NormalDist().inv_cdf(.95)
    p=hits/total
    return (p+z*z/(2*total)-z*((p*(1-p)+z*z/(4*total))/total)**.5)/(1+z*z/total)

def main(work,docs):
    first,second=[load(work/'module-study'/folder/'manifest.json') for folder in ('cncf','cncf-final')]
    for field in ('name','raw_sha','pixels'):
        overlap={r[field] for r in first}&{r[field] for r in second}
        if overlap: raise ValueError(f'{field} overlaps the design and final cohorts: {overlap}')
    earlier=load(docs/'module-shapes-comparison.json')['scenes']
    mask=load(docs/'module-mask-audit.json')
    overlap=({r['pixels'] for r in earlier}&{r['pixels'] for r in mask['rows']})
    # The all-white negative control is intentionally repeated; exclude only that control.
    old_blanks={r['pixels'] for r in earlier if r['id']=='blank'}
    if overlap-old_blanks: raise ValueError('Unexpected repeated layout pixels')
    final=load(docs/'module-retrieval-final.json')['cncf-final']
    report={'target':.90,'status':'not qualified for automatic decisions','cncf_disjoint_names':[
        len({r['name'] for r in first}),len({r['name'] for r in second})],
        'cncf_cross_split_shared_names_raw_hashes_or_pixels':0,
        'shared_shape_pixels':{'blank':len(overlap & old_blanks),'other':0},
        'retrieval':{},'masks':mask['summary'],'shape_model_sha256':sha256((work/'module-study/centers.pt').read_bytes()).hexdigest()}
    for style in ('stacked','icon'):
        qs=[q for q in final['queries'] if q['variant']==style and not q['absent']]
        rows=[q for q in qs if not q['exact_gallery_pixels']]
        wins=sum(r['methods']['both']['rank']==1 for r in rows)
        report['retrieval'][style]=dict(queries=len(rows),top1=wins,one_sided_95_lower=round(lower(wins,len(rows)),4),
            removed_identical=len(qs)-len(rows),top5=sum(r['methods']['both']['rank']<=5 for r in rows),
            selected_ge_090=sum(r['methods']['both']['score']>=.9 for r in rows),
            correct_ge_090=sum(r['methods']['both']['score']>=.9 and r['methods']['both']['rank']==1 for r in rows))
    report['absent']=final['summary']['absent']
    chosen=load(docs/'module-cnn-confirmation.json')
    report['cnn']=dict(choice=chosen['choice'],named_boxes=chosen['results']['confirm'][chosen['choice']]['hits'],
                       proposals=chosen['results']['confirm'][chosen['choice']]['pred'])
    (docs/'module-release-audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('docs',type=Path)
    a=p.parse_args()
    main(a.work,a.docs)
