"""Run existing NMA V6.6C renderer; verify new full-resolution exports."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from uuid import uuid4

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
IDS = ('1AAP','1BJ1','1BND','1NSI','1P0I','3QTK','3UL9','4M0F','BACE2','MAPT')
FIG = ROOT / 'outputs/figures/nma66c'
REPORT = ROOT / 'outputs/reports/nma66c'
HTML = ROOT / 'outputs/html/nma66c'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def summary(stdout):
    decoder = json.JSONDecoder()
    for line in reversed(list(range(len(stdout)))):
        if stdout[line] != '{' or (line and stdout[line-1] != '\n'):
            continue
        try:
            obj, _ = decoder.raw_decode(stdout[line:])
        except ValueError:
            continue
        if isinstance(obj, dict) and 'status' in obj and 'counts' in obj:
            return obj
    raise RuntimeError('Renderer summary not found')


def fresh(path, directory, previous):
    p = Path(path).resolve()
    check(p.is_relative_to(directory.resolve()), f'Unexpected output location: {p}')
    check(p.is_file() and p.stat().st_size > 0, f'Missing or empty: {p}')
    check(p not in previous, f'Output was already present: {p}')
    return p


def hash_file(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_images(png, tiff):
    with Image.open(png) as a, Image.open(tiff) as b:
        check(a.format == 'PNG' and b.format == 'TIFF', 'Wrong file format')
        for im in (a, b):
            check(im.size == (4800,3600), f'Unexpected dimensions: {im.size}')
            dpi = im.info.get('dpi', ())
            check(len(dpi) == 2 and all(abs(float(x)-600) <= 1 for x in dpi), f'Unexpected DPI: {dpi}')
        check(a.mode == b.mode and a.mode in ('RGB','RGBA'), 'Unexpected image mode')
        check(all(ch.getbbox() is None for ch in ImageChops.difference(a,b).split()), 'PNG/TIFF pixels differ')
        return {'size':list(a.size),'dpi':list(map(float,b.info['dpi'])), 'compression':b.info.get('compression'), 'pixel_equivalence':True}


def run_one(identifier, mode, html, timeout, out):
    previous = {p.resolve() for d in (FIG, REPORT, HTML) for p in d.glob('*') if p.is_file()}
    command = [sys.executable,'-u','-X','faulthandler',str(ROOT/'scripts/render_nma_v66c.py'), '--only',identifier,'--mode',mode,'--policy','chemistry','--display','residue','--no-preview']
    if html:
        command.append('--html')
    log = out / f'{identifier}_{mode}.log'
    print(f'RUNNING {identifier} {mode}', flush=True)
    with log.open('w',encoding='utf-8') as f:
        result = subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    check(result.returncode == 0, f'Renderer exit {result.returncode}; see {log}')
    obj = summary(log.read_text(encoding='utf-8',errors='replace'))
    check(obj['status']=='PASS_NMA66C_RENDER', f"Unexpected status: {obj['status']}")
    check(obj['counts']['unresolved']==0, 'Unresolved network connections')
    png = fresh(obj['png'], FIG, previous)
    tiff = fresh(obj['tiff'], FIG, previous)
    report = fresh(obj['report'], REPORT, previous)
    with report.open(encoding='utf-8-sig') as f:
        json.load(f)
    result = {'complex':identifier,'mode':mode,'status':'PASS_PRODUCTION_FILES','counts':obj['counts'],'images':verify_images(png,tiff),'files':{k:{'path':str(p),'sha256':hash_file(p)} for k,p in [('png',png),('tiff',tiff),('report',report)]},'log':str(log),'html_status':'NOT_REQUESTED','scientific_validation':False}
    if html:
        h = obj['html']
        check(h['status']=='EXPORTED_NOT_BROWSER_VALIDATED',f"Unexpected HTML status: {h['status']}")
        p = fresh(h['path'], HTML, previous)
        result['files']['html']={'path':str(p),'sha256':hash_file(p)}
        result['html_status']=h['status']
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only',nargs='+',choices=IDS,default=list(IDS))
    ap.add_argument('--mode',choices=['embedded','hybrid','atomic','ribbon'],default='embedded')
    ap.add_argument('--html',action='store_true',help='Also export HTML; renderer may use different surface opacity')
    ap.add_argument('--timeout',type=int,default=1800)
    args=ap.parse_args()
    if args.timeout <= 0 or len(set(args.only)) != len(args.only):
        ap.error('Timeout must be positive and IDs unique')
    out=ROOT/'outputs/reports/nma66c_production'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True)
    rows=[]
    for identifier in args.only:
        try:
            row=run_one(identifier,args.mode,args.html,args.timeout,out)
        except Exception as e:
            row={'complex':identifier,'mode':args.mode,'status':'FAIL','error':str(e),'log':str(out/f'{identifier}_{args.mode}.log')}
        rows.append(row)
        print(identifier,row['status'],row.get('error',''),flush=True)
        (out/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    passed=sum(r['status']=='PASS_PRODUCTION_FILES' for r in rows)
    print(f'PRODUCTION FILE CHECK: {passed}/{len(rows)}; manifest: {out / "manifest.json"}')
    return int(passed != len(rows))


if __name__=='__main__':
    raise SystemExit(main())
