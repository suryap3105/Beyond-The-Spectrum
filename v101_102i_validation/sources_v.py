"""Download only public survey metadata. Retain provenance and verify offline reuse."""
import sys,hashlib,gzip,json,requests,time,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent;R=D.parent;I=R/'v101_102i';S=D/'sources';S.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock():
    assert sha(D/'plan.json')==(D/'plan.sha256').read_text().strip()
def fetch(key,url,params=None,post=False,live=False,minimum=1):
    dest=S/(key+'.gz');stamp=S/(key+'.json')
    spec=dict(url=url,params=params,post=post)
    if stamp.is_file():
        m=json.loads(stamp.read_text())
        assert m['request']==spec and sha(dest)==m['hash']
        return gzip.decompress(dest.read_bytes())
    if not live:raise FileNotFoundError(key)
    for j in range(2):
        try:
            r=requests.post(url,json=params,timeout=(10,55)) if post else requests.get(url,params=params,timeout=(10,55))
            r.raise_for_status();raw=r.content;assert len(raw)>=minimum
            if post:assert isinstance(r.json(),list)
            dest.write_bytes(gzip.compress(raw,mtime=0))
            stamp.write_text(json.dumps(dict(request=spec,hash=sha(dest),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
            return raw
        except Exception as ex:
            if j:raise
            time.sleep(2)
def run(live):
    lock()
    for o in ['314051320244339039','171141216532430993']:
        b=json.loads(fetch('fp_'+o,'https://api.lsst.fink-portal.org/api/v1/fp',dict(diaObjectId=o,columns='r:diaObjectId,r:midpointMjdTai,r:psfFlux,r:psfFluxErr,r:band'),True,live))
        print(o,len(b),b[:1],set(x.get('r:band') for x in b),flush=True)
    sys.path.insert(0,str(R/'v101_102a'))
    import fetch_a as tap
    tap.S=S/'tap';tap.S.mkdir(exist_ok=True)
    import pandas as pd
    t=pd.read_csv(I/'ztf_matches.csv').fillna('')
    ids=set(t.oid)|set(t.hint);ids.discard('')
    import re
    assert all(re.fullmatch(r'ZTF[0-9]{2}[a-z]{7}',o) for o in ids)
    for tbl in ['forced_photometry','detection']:
        a=tap.csv('SELECT '+tap.COLS[tbl]+' FROM ztf.'+tbl+' WHERE oid IN ('+','.join("'"+o+"'" for o in sorted(ids))+') AND fid IN (1,2) AND mjd < 61391',tbl,live)
        print(tbl,len(a),a.groupby(['oid','fid']).size().unstack())
if __name__=='__main__':run('live' in sys.argv)
