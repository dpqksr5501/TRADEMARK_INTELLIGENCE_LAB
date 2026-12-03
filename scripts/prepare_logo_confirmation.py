"""Select unseen project identities by fixed hash; retrieve official layouts from a pinned CNCF tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from PIL import Image
REVISION='64e9b173afa1ce482702ffa85d3f6cf60b49835a'
def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'TrademarkIntelligenceLab-evaluation'}),timeout=40) as r:
        return r.read()
def prepare(output,tree,offset=0):
    if not tree.exists():
        tree.write_bytes(fetch(f'https://api.github.com/repos/cncf/artwork/git/trees/{REVISION}?recursive=1'))
    data=json.loads(tree.read_text(encoding='utf-8-sig'))
    if data['sha']!=REVISION or data['truncated']:
        raise ValueError('Expected complete and pinned tree')
    available={}
    for r in data['tree']:
        parts=r['path'].split('/')
        if (len(parts)==5 and parts[0]=='projects' and parts[2] in ('icon','stacked','horizontal')
                and parts[3]=='color' and parts[4]==f'{parts[1]}-{parts[2]}-color.png' and r['size']<=400000):
            available.setdefault(parts[1],{})[parts[2]]=r
    identities=sorted((name for name,forms in available.items() if len(forms)==3),
                      key=lambda name:sha256(('lab-90-confirmation:'+name).encode()).digest())[offset:offset+44]
    if len(identities)!=44: raise ValueError('Not enough eligible project identities')
    output.mkdir(parents=True,exist_ok=True)
    def save(task):
        name,variant,role=task
        record=available[name][variant]
        source='https://raw.githubusercontent.com/cncf/artwork/'+REVISION+'/'+quote(record['path'])
        path=output/f'{name}-{variant}.png'
        original=path.with_suffix('.original.png')
        raw=original.read_bytes() if original.exists() else fetch(source)
        if sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=record['sha']:
            raise ValueError('Wrong Git blob: '+name)
        if not original.exists(): original.write_bytes(raw)
        with Image.open(BytesIO(raw)) as image:
            image=image.convert('RGBA')
            image.thumbnail((640,640),Image.Resampling.LANCZOS)
        flat=Image.new('RGB',image.size,'white')
        flat.paste(image,mask=image.getchannel('A'))
        flat.save(path)
        return dict(id=path.name,file=path.name,name=name,role=role,variant=variant,source=source,
                    raw_sha=sha256(raw).hexdigest(),pixels=sha256(flat.tobytes()).hexdigest())
    tasks=[(n,v,'gallery' if v=='horizontal' else 'query') for n in identities[:36] for v in ('horizontal','stacked','icon')]
    tasks.extend((n,'stacked','absent') for n in identities[36:])
    with ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(save,tasks))
    (output/'manifest.json').write_text(json.dumps(rows,indent=2))
    print(len(identities),len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('tree',type=Path)
    p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    prepare(a.output,a.tree,a.offset)
