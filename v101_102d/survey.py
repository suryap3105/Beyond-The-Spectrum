"""Public position-only catalogue queries. Only prior historical and already inspected retrospective identities."""
from pathlib import Path
import json,os,gzip,hashlib,requests,time,io,sys,threading,re
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
P=Path(__file__).resolve().parent
ROOT=P.parent; PRE=ROOT/'v101_102r'; S=P/'sources';R=P/'results'
DUST=60675.
def now():return datetime.now(timezone.utc).isoformat()
def target():
    h=pd.read_csv(PRE/'results/roster.csv',index_col=0,float_precision='round_trip').query('clean')
    a=pd.read_csv(ROOT/'v101/results/parents.csv',index_col=0,float_precision='round_trip')
    a=a[a['sample'].eq('future')]
    assert len(h)==5057 and len(a)==2063 and a.truth.isna().all()
    cols=['ra','dec','Q_D','MWEBV']
    frame=pd.concat([h[cols].assign(cohort='development',usable=True),a[cols].assign(cohort='retrospective',usable=a.ok_gr)])
    assert frame.index.is_unique and frame.index.str.fullmatch(r'ZTF[0-9]{2}[a-z]{7}').all()
    assert np.isfinite(frame[['ra','dec']]).all().all()
    return frame
def writeonce(f,b):
    tmp=f.with_suffix(f.suffix+'.part')
    tmp.write_bytes(b);tmp.replace(f)
sdss_url="https://skyserver.sdss.org/dr14/SkyServerWS/SearchTools/SqlSearch"
sql="""SELECT t.idx,p.objID AS galaxy,p.ra,p.dec,p.petroRad_r AS radius,p.g,p.r,p.i,p.err_g,p.err_r,p.err_i,n.distance*60 AS sep,ph.z AS pz,ph.zErr AS pe,ph.nnCount AS nn,s.z AS sz,s.zErr AS se,s.zWarning AS zw,s.class AS kind,s.specObjID AS specid,s.mjd AS specmjd
FROM (VALUES {values}) AS t(idx,ra,dec)
CROSS APPLY dbo.fGetNearbyObjEq(t.ra,t.dec,0.75) n
JOIN PhotoObjAll p ON n.objID=p.objID
LEFT JOIN Photoz ph ON ph.objID=p.objID
LEFT JOIN SpecObj s ON s.bestobjid=p.objid
WHERE p.type=3 AND p.clean=1 AND p.mode=1 AND p.r BETWEEN 8 AND 24"""
def send(start):
    frame=target_frame.iloc[start:start+38]
    dest=S/'dr14'/f"q{start:05}.json.gz"
    values=",".join(f"({start+k},{r.ra:.9f},{r.dec:.9f})" for k,r in enumerate(frame.itertuples()))
    q=sql.format(values=values);digest=hashlib.sha256(q.encode()).hexdigest()
    if dest.is_file():
        data=json.loads(gzip.decompress(dest.read_bytes()))
        assert data["query_hash"]==digest
        return len(data["rows"])
    for k in range(4):
        try:
            r=requests.get(sdss_url,params={"cmd":q,"format":"csv"},timeout=(10,55))
            if r.status_code==429:time.sleep(max(20,int(r.headers.get("Retry-After",20))));continue
            r.raise_for_status()
            a=pd.read_csv(io.BytesIO(r.content),comment="#",dtype={'galaxy':str,'specid':str},float_precision='round_trip')
            if not {'idx','galaxy','pz','pe','sz','se','sep','radius'}<=set(a):raise ValueError(r.text[:140])
            if len(a) and not a.idx.between(start,start+len(frame)-1).all():raise ValueError('Unexpected index')
            data=dict(queried=now(),query_hash=digest,n=len(frame),rows=a.astype(object).where(a.notna(),None).to_dict("records"))
            writeonce(dest,gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
            time.sleep(.55)
            return len(a)
        except (requests.RequestException,ValueError,KeyError) as err:
            if k==3:print("Failed",start,str(err)[:140],flush=True);return -1
            time.sleep(3*(k+1))
    return -1
if __name__=='__main__':
    (S/'dr14').mkdir(exist_ok=True,parents=True)
    target_frame=target()
    target_frame.to_csv(S/'coordinates.csv')
    with ThreadPoolExecutor(2) as w:
        rows=[]
        for n in w.map(send,range(0,len(target_frame),38)):
            rows.append(n)
            if len(rows)%25==0:print('SDSS batches',len(rows),'rows',sum(rows),'failed',rows.count(-1),flush=True)
    print("SDSS",len(rows),"batches",sum(rows),"rows",rows.count(-1),"failed",flush=True)
    if min(rows)<0:raise RuntimeError('Incomplete public footprint')
    (S/'dr14.done').write_text(str(len(rows)))
