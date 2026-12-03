"""Restore the exact Commons evaluation images described in the checked-in attribution report."""
import argparse
from base64 import b64decode, b64encode
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from PIL import Image

def fetch(url):
    request=Request(url, headers={'User-Agent':'TrademarkIntelligenceLab/1.0 (public logo evaluation)'})
    with urlopen(request, timeout=30) as response:
        return response.read()

def prepare(report,output,reuse,chrome):
    data=json.loads(report.read_text(encoding='utf8'))['brands']
    groups={}
    with ExitStack() as manager:
        page=None
        for row in data['gallery']+data['sources']:
            group,filename=row['id'].split('/')
            if group not in ('brands','extra-brands') or Path(filename).name!=filename:
                raise ValueError('Unexpected image identifier')
            item={k:v for k,v in row.items() if k!='id'}
            dest=output/group/filename
            cached=reuse/group/filename if reuse is not None else dest
            if cached.exists():
                with Image.open(cached) as src: image=src.convert('RGB')
            else:
                query=urlencode(dict(action='query',format='json',titles=item['title'],prop='imageinfo',iiprop='url|mime'))
                metadata=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+query))
                info=next(iter(metadata['query']['pages'].values()))['imageinfo'][0]
                raw=fetch(info['url'])
                if sha256(raw).hexdigest()!=item['raw_sha']:
                    raise ValueError('The public file changed; use the archived source revision: '+item['source'])
                if info['mime']=='image/svg+xml':
                    if not chrome: raise ValueError('Supply --browser to rasterize the SVG inputs.')
                    if page is None:
                        from playwright.sync_api import sync_playwright
                        pw=manager.enter_context(sync_playwright())
                        browser=pw.chromium.launch(executable_path=str(chrome),args=['--disable-background-networking'])
                        manager.callback(browser.close)
                        page=browser.new_page()
                        page.route('http**/*',lambda route:route.abort())
                    encoded=page.evaluate("""async bytes=>{
                        const i=new Image(); i.src='data:image/svg+xml;base64,'+bytes; await i.decode();
                        const c=document.createElement('canvas'), s=640/Math.max(i.naturalWidth,i.naturalHeight);
                        c.width=Math.max(1,Math.round(i.naturalWidth*s));c.height=Math.max(1,Math.round(i.naturalHeight*s));
                        c.getContext('2d').drawImage(i,0,0,c.width,c.height);return c.toDataURL().split(',')[1]
                    }""",b64encode(raw).decode())
                    raw=b64decode(encoded)
                with Image.open(BytesIO(raw)) as im: rgba=im.convert('RGBA')
                rgba.thumbnail((640,640))
                image=Image.new('RGB',rgba.size,'white')
                image.paste(rgba,mask=rgba.getchannel('A'))
            if sha256(image.tobytes()).hexdigest()!=item['pixels']:
                raise ValueError('Pixels do not match the measured revision: '+row['id'])
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest!=cached or not dest.exists(): image.save(dest)
            groups.setdefault(group,[]).append(item)
    for group,rows in groups.items():
        (output/group/'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    print('Verified',sum(map(len,groups.values())),'gallery and query inputs.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('output',type=Path,help='Fresh module-study data folder.')
    p.add_argument('--reuse',type=Path,help='Reuse previously rasterized images and verify their exact pixel hashes.')
    p.add_argument('--browser',type=Path)
    a=p.parse_args()
    prepare(a.report,a.output,a.reuse,a.browser)
