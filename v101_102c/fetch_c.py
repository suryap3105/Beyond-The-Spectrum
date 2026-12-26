"""Read public archives and produce a deterministic offline cache for PHASE-ZTF C."""
from pathlib import Path
import sys,hashlib,gzip,requests,time,json,datetime,re,io
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent;R=P/'results';S=P/'sources'
PRE=ROOT/'v101_102b';OLD=PRE/'results';A=ROOT/'v101_102a'
API='https://api.ztf.fink-portal.org/api/v1/'
END=60675.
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
def cohort():
    h=df(ROOT/'v101s/results/joint_parents.csv')
    a=df(OLD/'admission.csv')
    z=a[(a.draw&a.status.eq('unconfirmed'))|a.status.eq('sparse')]
    assert sum(~h.quality)==1493 and len(z)==392 and z.index.is_unique
    return h[~h.quality].copy(),z.copy()
def catalogs(live):
    prepare()
    for prefix in ['SN 2024','AT 2024','SN 2023','SN 2022','SN 2021','SN 2020','SN 2019','SN 2018']:
        rows=request('catalogues/'+prefix.replace(' ',''),API+'resolver',live,dict(resolver='tns',name=prefix,nmax=200000),True,'list')
        print(prefix,len(rows),len(set(t['d:fullname'] for t in rows)),flush=True)
    b=request('catalogues/franken', 'https://zenodo.org/records/16953206/files/frankenblast_spectroscopic_SN_sample.csv?download=1', live)
    assert hashlib.md5(b).hexdigest()=='00c4633f9c56bf35164f7faeba368454'
    for key,path in [('updates25','sn2025/upd25.html'),('updates26','sn2026/upd26.html')]:
        try:request('catalogues/'+key,'https://www.rochesterastronomy.org/'+path,live)
        except (requests.HTTPError,FileNotFoundError):print('Unavailable',key)
def alerts(live):
    prepare()
    h,z=cohort();oids=sorted(z.index)+sorted(h.index);assert len(set(oids))==1885
    cols='objectId,jd,exptime,fid,field,pid,ra,dec,isdiffpos,magpsf,sigmapsf,diffmaglim,rb,drb,candid,programid,fwhm,nbad,magzpsci'
    def query(i):
        ids=oids[i:i+36];assert all(re.fullmatch('ZTF[12][0-9][a-z]{7}',k) for k in ids)
        params={'objectId':','.join(ids),'columns':','.join('i:'+k for k in cols.split(',')),'withupperlim':True}
        a=request(f'alerts/b{i:04}',API+'objects',live,params,True,'alerts',1.)
        if i%360==0:print(i,len(a),flush=True)
        return len(a)
    with ThreadPoolExecutor(2) as w:print('Recovered public alert rows',sum(w.map(query,range(0,len(oids),36))),flush=True)
if __name__=='__main__':
    if 'catalogues' in sys.argv:catalogs('live' in sys.argv)
    if 'alerts' in sys.argv:alerts('live' in sys.argv)
