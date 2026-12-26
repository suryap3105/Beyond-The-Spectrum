"""SkyServer DR14 public galaxy catalogue. Only integer row and RA, Dec leave this process."""
import csv, gzip, json, hashlib, time, io, subprocess
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from schema import base,sql
D=Path(__file__).resolve().parent
CACHE=D/'cache'/'sdss'
BATCH=32
LOCK='b69d5ce41a1914431a9a85c6127a58e01b201059'
QHASH='996a1af8949dd894f1e0fc16656498d6699e3d97c008de05bf77a1a0b369b9f2'
def sha(x):return hashlib.sha256(x).hexdigest()
def tracked(name,rev):
    assert subprocess.check_output(['git','-C',str(D),'show',rev+':'+name])==(D/name).read_bytes()
def roster():
    if not __debug__:raise RuntimeError('Assertions required')
    tracked('eligibility/query_positions.csv',LOCK)
    buf=(D/'eligibility/query_positions.csv').read_bytes()
    assert sha(buf)==QHASH
    rows=list(csv.DictReader(io.StringIO(buf.decode())))
    assert len(rows)==3688 and list(rows[0])==['idx','ra','dec']
    assert all(int(r['idx'])==j and 0<=float(r['ra'])<360 and -90<=float(r['dec'])<=90 for j,r in enumerate(rows))
    return rows
def query(rows):
    values=','.join('(%d,%.8f,%.8f)'%(int(v['idx']),float(v['ra']),float(v['dec'])) for v in rows)
    return sql.replace('SELECT t.idx,','SELECT t.idx,c.nfield,').replace('OUTER APPLY','CROSS APPLY (SELECT COUNT(*) AS nfield FROM dbo.fGetNearbyObjEq(t.ra,t.dec,0.75)) c\nOUTER APPLY').format(values=values)
def parse(buf,rows):
    st=buf.decode('utf-8-sig')
    recs=list(csv.DictReader(line for line in st.splitlines() if line.strip() and not line.startswith('#')))
    if not recs or not {'idx','nfield','galaxy','pc','sz','specmjd','pe','expab','devpa'}<=set(recs[0]):
        msg=st[:140].split('VALUES')[0].replace('\n',' ')
        raise ValueError('Missing DR14 columns: '+msg)
    assert {r['idx'] for r in recs}=={r['idx'] for r in rows}
    assert len(recs)<490000 and all(r['nfield'].isdigit() and None not in r for r in recs)
    return recs
def send(rows):
    q=query(rows)
    h=sha(q.encode())
    start=int(rows[0]['idx'])
    file=CACHE/f'{start:04d}.json.gz'
    if file.exists():
        d=json.loads(gzip.decompress(file.read_bytes()))
        assert d['query']==h and len(rows)==d['n']
        return True
    uri=base+urlencode({'cmd':q,'format':'csv'})
    assert base=='https://skyserver.sdss.org/dr14/SkyServerWS/SearchTools/SqlSearch?'
    for j in range(4):
        try:
            with urlopen(uri,timeout=65) as r:
                assert r.status==200 and r.url.startswith(base)
                buf=r.read()
            recs=parse(buf,rows)
            data=dict(query=h,n=len(rows),utc=datetime.now(timezone.utc).isoformat(),raw_sha256=sha(buf),records=recs)
            tmp=file.with_suffix('.part')
            tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
            tmp.replace(file)
            time.sleep(.8)
            return True
        except Exception as exc:
            detail=type(exc).__name__+' '+str(exc)[:145] if isinstance(exc,(ValueError,HTTPError)) else type(exc).__name__+' '+str(getattr(exc,'reason',''))[:80]
            if j==0 or j==3:print('Batch',start,'attempt',j+1,detail,flush=True)
            if isinstance(exc,ValueError) or isinstance(exc,HTTPError) and exc.code in (400,403,404,414):break
            if j<3:time.sleep(30 if isinstance(exc,HTTPError) and exc.code==429 else 3*(j+1))
    return False
def main():
    for f in ['H0_CONFIG.json','H0_PREREGISTRATION.md','fetch.py','schema.py']:tracked(f,'HEAD')
    assert sha((D/'H0_CONFIG.json').read_bytes())=='44ef5516f3bd4705daf8685474ff2069dbbcd4e35c880fd59cda692125e94750'
    rows=roster()
    CACHE.mkdir(exist_ok=True,parents=True)
    jobs=[rows[j:j+BATCH] for j in range(0,len(rows),BATCH)]
    if not send(jobs[0]):raise RuntimeError('First batch unavailable. No further requests sent.')
    print('First response verified. Total batches',len(jobs),flush=True)
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(send,x) for x in jobs[1:]]
        done=1
        for i,f in enumerate(as_completed(futures),2):
            done+=int(f.result())
            if i%10==0:print('Checked',i,'complete',done,flush=True)
    print('Verified batches',done,'of',len(jobs),flush=True)
if __name__=='__main__':main()
