"""Acquire science exposures only for comparison-star calibration. No job submission."""
import sys, time, csv, json, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import requests

L=Path(__file__).resolve().parent
dest=L/'sources/comparisons'
local=threading.local()
def urls(out=L/'results'):
    events={}
    with (out/'event_accounting.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status'] in ('INCLUDED','CLOCK_UNVERIFIED'):
                events[row['obs']]=row['name']
    for n in sorted(set(events.values())):
        for g in json.loads((L/'sources'/f'field_{n}.json').read_bytes())['data']:
            tok=g['product_id'].split(':')[-1].split('.')[0]
            if events.get(tok)==n:
                u=g['cutout_url']
                if not u.startswith('https://sbnsurveys.astro.umd.edu/api/images/urn:nasa:pds:gbo.ast.atlas.survey.') or 'size=0.16deg' not in u:raise ValueError(u)
                yield tok,u
def fetch(item):
    tok,u=item
    p=dest/(tok+'.fits')
    if (L/'sources/stamps'/p.name).exists() or p.exists():return tok,'saved'
    if not hasattr(local,'s'):local.s=requests.Session()
    for attempt in range(2):
        try:
            r=local.s.get(u,timeout=(10,35))
            code=str(r.status_code)
            if r.ok and r.content.startswith(b'SIMPLE  ') and tok.encode() in r.content[:60000] and len(r.content)%2880==0:
                with p.open('xb') as f:f.write(r.content)
                time.sleep(.38)
                return tok,'retrieved'
            if r.status_code in (400,403,404):break
            time.sleep(15 if r.status_code==429 else 2)
        except requests.RequestException as err:code=type(err).__name__
    return tok,code
if __name__=='__main__':
    if (L/'seal.json').exists():raise ValueError('sealed')
    dest.mkdir(exist_ok=True)
    result=Counter()
    with ThreadPoolExecutor(3) as pool:
        for i,(tok,code) in enumerate(pool.map(fetch,urls()),1):
            if code not in ('saved','retrieved'):print(tok,code,flush=True)
            result[code]+=1
            if i%60==0:print(i,result,flush=True)
    print(result)
