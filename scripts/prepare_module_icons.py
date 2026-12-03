"""Rasterize selected official icon archives for the paired external-family checks."""
import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile
from PIL import Image
from playwright.sync_api import sync_playwright

FAMILIES = {
    'fontawesome': ('package/svgs/', ['solid/caret-up','regular/circle','solid/plus','solid/diamond','solid/bars','solid/star','solid/heart','solid/fish','regular/lightbulb'], 'package/LICENSE.txt'),
    'mdi': ('package/svg/', ['triangle','circle-outline','plus','cards-diamond','menu','star','heart','fish','lightbulb-outline'], 'package/LICENSE'),
}
LABELS = ('triangle','ring','cross','diamond','bars','star','heart','fish','bulb')

def prepare(family, archive, dest, browser):
    prefix, entries, license_file = FAMILIES[family]
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package, sync_playwright() as pw:
        instance = pw.chromium.launch(executable_path=str(browser), args=['--disable-background-networking'])
        page = instance.new_page()
        page.route('http**/*', lambda route: route.abort())
        for name, entry in zip(LABELS, entries, strict=True):
            svg = package.extractfile(prefix+entry+'.svg').read()
            encoded = page.evaluate("""async data=>{
                const i=new Image(); i.src='data:image/svg+xml;base64,'+data; await i.decode();
                const c=document.createElement('canvas'); c.width=c.height=192;
                const s=180/Math.max(i.naturalWidth,i.naturalHeight);
                c.getContext('2d').drawImage(i,0,0,i.naturalWidth*s,i.naturalHeight*s);
                return c.toDataURL().split(',')[1];
            }""", b64encode(svg).decode())
            mask = Image.open(BytesIO(b64decode(encoded))).getchannel('A')
            mask.crop(mask.getbbox()).save(dest/(name+'.png'))
        instance.close()
        (dest/'LICENSE.txt').write_bytes(package.extractfile(license_file).read())
    (dest/'source.sha256').write_text(sha256(archive.read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('family',choices=FAMILIES)
    for arg in ('archive','dest','browser'): p.add_argument(arg,type=Path)
    args=p.parse_args()
    prepare(args.family,args.archive,args.dest,args.browser)
