"""Read public archives and produce a deterministic offline cache for PHASE-ZTF D."""
from pathlib import Path
import sys,hashlib,gzip,requests,time,json,datetime,re,io
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent;R=P/'results';S=P/'sources'
PRE=ROOT/'v101_102b';OLD=PRE/'results';A=ROOT/'v101_102a'
API='https://api.ztf.fink-portal.org/api/v1/'
START=60675.;END=61040.;C=ROOT/'v101_102c'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def df(p):return pd.read_csv(p,index_col=0,float_precision='round_trip',low_memory=False)
def prepare():
    for p in [S,R]:p.mkdir(exist_ok=True)
def request(name,url,live,params=None,post=False,mode='bytes',wait=.7):
    path=S/(name+'.gz');meta=S/(name+'.json')
    plan=dict(url=url,params=params,method='POST' if post else 'GET',mode=mode)
    if meta.exists():
        m=json.loads(meta.read_text())
        if any(m[k]!=v for k,v in plan.items()) or sha(path)!=m['sha256']:raise ValueError('Snapshot mismatch '+name)
        raw=gzip.decompress(path.read_bytes())
        return json.loads(raw) if mode in ['alerts','list'] else raw
    if not live:raise FileNotFoundError(meta)
    path.parent.mkdir(exist_ok=True,parents=True)
    for rep in range(3):
        try:
            if post:v=requests.post(url,json=params,timeout=(15,100))
            else:v=requests.get(url,params=params,timeout=(15,100))
            if v.status_code==429:
                time.sleep(max(25,int(v.headers.get('Retry-After',25))));continue
            v.raise_for_status();raw=v.content
            m=dict(**plan,utc=stamp(),source_sha256=hashlib.sha256(raw).hexdigest())
            if mode in ['alerts','list']:
                a=v.json();assert isinstance(a,list);m['returned']=len(a)
                if mode=='alerts':
                    ids=set(params['objectId'].split(','))
                    assert all(b['i:objectId'] in ids for b in a)
                    a=[r for r in a if float(r['i:jd'])-2400000.5<END and int(r['i:fid']) in (1,2)]
                    raw=json.dumps(a,separators=(',',':')).encode()
                else:assert 0<len(a)<params['nmax']
                m['retained']=len(a)
            elif mode=='ibe':
                if b'ERROR' in raw[:1200] or b'obsjd' not in raw[:1200] or b'OVERFLOW' in raw[:1200]:raise ValueError(raw[:600])
            else:assert len(raw)>5000
            path.write_bytes(gzip.compress(raw,mtime=0))
            m['sha256']=sha(path);meta.write_text(json.dumps(m,indent=2))
            if wait:time.sleep(wait)
            return a if mode in ['list','alerts'] else raw
        except (requests.RequestException,ValueError,AssertionError) as e:
            print(name,rep,str(e)[:190],flush=True)
            if rep==2:raise
            time.sleep(3*(rep+1))
    raise RuntimeError(name+' service unavailable')

def index(live):
    prepare()
    for prefix in ['AT 2025','SN 2025']:
        q=request('registry/'+prefix.replace(' ',''),API+'resolver',live,dict(resolver='tns',name=prefix,nmax=200000),True,'list')
        print(prefix,len(q),len(set(a['d:fullname'] for a in q)),flush=True)
    print('C policy digest',sha(C/'schedule_c.py'),flush=True)
def exposures(live):
    url='https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci'
    def job(a):
        b=min(a+40,61040)
        where=f"expid >= {(a-57754)*100000} and expid < {(b-57754)*100000} and ccdid=1 and qid=1 and filtercode in ('zg','zr')"
        q=request('exposures/t'+str(a),url,live,dict(where=where,columns='obsjd,exptime,field,filtercode,expid'),False,'ibe',1.)
        n=int(re.search(rb'RowsRetrieved\s*=\s*(\d+)',q).group(1))
        assert n<100000 and n==sum(l.strip().startswith(b'24') for l in q.splitlines())
        return n
    with ThreadPoolExecutor(2) as pool:print('Exposure rows',sum(pool.map(job,range(60675,61040,40))))
if __name__=='__main__':
    if 'index' in sys.argv:index('live' in sys.argv)
    if 'exposures' in sys.argv:exposures('live' in sys.argv)
