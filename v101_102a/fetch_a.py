"""Only public historical queries. Reuse the exact ADQL and byte hashes when replaying."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,requests,gzip,io,hashlib,time,json,sys,re
P=Path(__file__).resolve().parent;ROOT=P.parent;R=P/'results';S=P/'sources'
J=ROOT/'v101s';A=J/'results';H=ROOT/'v104c';END=60675
tap='https://tap.alerce.online/tap/sync'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def prepare():
    R.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
def now():return datetime.now(timezone.utc).isoformat()
def csv(q,name,live=False):
    out=S/(name+'.csv.gz');info=S/(name+'.json')
    if info.exists():
        m=json.loads(info.read_text())
        if m['query']!=q or sha(out)!=m['sha256']:raise ValueError('Snapshot mismatch '+name)
        return pd.read_csv(out,dtype={'pid':str,'candid':str,'parent_candid':str})
    if not live:raise FileNotFoundError(name)
    params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=200000,QUERY=q)
    for i in range(4):
        try:
            v=requests.get(tap,params=params,timeout=(12,65))
            if v.status_code==429:
                time.sleep(max(25,int(v.headers.get('Retry-After',25))));continue
            if not v.ok:raise ValueError(str(v.status_code)+' '+v.text[:190])
            raw=v.content.replace(b'\r\r\n',b'\n')
            a=pd.read_csv(io.BytesIO(raw),dtype={'pid':str,'candid':str,'parent_candid':str})
            if 'oid' not in a or len(a)>=200000:raise ValueError(v.text[:200])
            out.write_bytes(gzip.compress(raw,mtime=0))
            info.write_text(json.dumps(dict(endpoint=tap,query=q,fetched=now(),n=len(a),sha256=sha(out),raw_sha256=hashlib.sha256(v.content).hexdigest()),indent=2))
            time.sleep(.6)
            return a
        except (ValueError,requests.RequestException) as e:
            print(name,str(e)[:190],flush=True)
            if i==3:raise
            time.sleep(3*(i+1))
    raise RuntimeError('Rate limited '+name)
COLS=dict(detection='oid,mjd,fid,candid,pid,ra,dec,magpsf,sigmapsf,rb,isdiffpos,diffmaglim,rfid,dubious',
    non_detection='oid,fid,mjd,diffmaglim',
    forced_photometry='oid,mjd,fid,pid,ra,dec,mag,e_mag,isdiffpos,dubious,rfid,parent_candid,diffmaglim,procstatus,sciinpseeing')
def job(args):
    ids,prefix,t,j,live=args
    assert 0<len(ids)<=64 and all(re.fullmatch(r'ZTF[12][0-9][a-z]{7}',k) for k in ids)
    q=f"SELECT {COLS[t]} FROM ztf.{t} WHERE oid IN ("+','.join("'"+k+"'" for k in ids)+") AND fid IN (1,2) AND mjd < 60675"
    out=csv(q,f'{prefix}_{t}_{j:04}',live)
    assert set(out.oid)<=set(ids) and out.fid.isin([1,2]).all() and out.mjd.lt(END).all()
    return t,out
def get(ids,prefix,tables,live=False):
    ids=sorted(ids);assert len(set(ids))==len(ids)
    todo=[(ids[j:j+64],prefix,t,j,live) for j in range(0,len(ids),64) for t in tables]
    result={t:[] for t in tables}
    with ThreadPoolExecutor(2) as w:
        for t,out in w.map(job,todo):result[t].append(out)
    return {t:pd.concat(a,ignore_index=True) if a else pd.DataFrame(columns=COLS[t].split(',')) for t,a in result.items()}
def history():
    f=A/'joint_parents.csv'
    assert sha(f)==json.loads((H/'reproduction.json').read_text())['sha256']['v101s/results/joint_parents.csv']
    h=pd.read_csv(f,index_col=0,float_precision='round_trip')
    assert len(h)==4577 and (~h.quality).sum()==1493 and h.index.is_unique and h.parent.is_unique
    return h
def sparse(live=False):
    h=history()
    return get(h.index[~h.quality],'sparse',['detection','forced_photometry'],live)
if __name__=='__main__':
    prepare()
    for k,v in sparse('live' in sys.argv).items():print(k,len(v),v.oid.nunique(),flush=True)
