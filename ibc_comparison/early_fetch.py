"""Retrieve public pre-2024 ZTF histories by public ID, with no outcome columns."""
import csv,gzip,io,json,time,re,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
HERE=Path(__file__).resolve().parent
ROOT=HERE/'early'
ROOT.mkdir(exist_ok=True)
FIELDS='i:objectId,i:jd,i:fid,i:diffmaglim,i:sgmag1,i:srmag1,i:simag1,i:szmag1,i:sgscore1,i:distpsnr1,i:distpsnr2,i:distnr,i:magnr,i:magpsf,i:sigmapsf,i:isdiffpos,i:rb,d:tag'
def ask(ids):
    assert all(re.fullmatch('ZTF[0-9]{2}[a-z]{7}',key) for key in ids)
    r=requests.post('https://api.ztf.fink-portal.org/api/v1/objects',
        json={'objectId':','.join(ids),'withupperlim':True,'columns':FIELDS,'output-format':'csv'},timeout=(10,40))
    if r.status_code==429:
        time.sleep(30)
    if not r.ok:raise ValueError(str(r.status_code)+' '+r.text[:200])
    content=r.content.replace(b'\r\r\n',b'\n')
    head=content.split(b'\n')[0]
    if b'i:objectId' not in head:raise ValueError(str(head[:120]))
    return content

def fetch(ids):
    kind='alert'
    key=hashlib.sha256(','.join(ids).encode()).hexdigest()[:16]
    path=ROOT/kind/(key+'.csv.gz')
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.with_suffix('.json').exists():return
    for i in range(2):
        try:
            q=ask(ids)
            it=csv.DictReader(io.StringIO(q.decode()))
            records=list(it)
            assert len(records)<120000
            idcol='i:objectId'
            assert set(x[idcol] for x in records)<=set(ids)
            path.write_bytes(gzip.compress(q,compresslevel=2,mtime=0))
            path.with_suffix('.json').write_text(json.dumps(dict(ids=ids,rows=len(records),sha=hashlib.sha256(q).hexdigest())))
            print(kind,key,len(ids),len(records),len(set(x[idcol] for x in records)),flush=True)
            return
        except Exception as e:
            print(kind,key,str(e)[:180],flush=True)
            if i==1:raise RuntimeError(f'Failed alert batch {key}') from e
            time.sleep(2+i*2)

def run():
    ids=sorted({r['oid'] for r in csv.DictReader(open(HERE/'precision/cohort.csv'))})
    assert len(ids)==3818
    if '--test' in sys.argv:
        raw=ask(ids[-32:])
        print(raw[:320],len(raw),flush=True)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,[ids[i:i+40] for i in range(0,len(ids),40)]))
if __name__=='__main__': run()
