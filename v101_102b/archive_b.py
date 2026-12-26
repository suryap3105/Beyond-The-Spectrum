"""Immutable public catalogue inputs. No requests for prospective identifications."""
from pathlib import Path
import sys,requests,gzip,hashlib,json,io,re,datetime,time
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent;ROOT=P.parent;A=P.parent/'v101_102a';R=P/'results';S=P/'sources'
END=60675.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def getfile(name,url,live):
    p=S/(name+'.gz');j=S/(name+'.json')
    if j.exists():
        a=json.loads(j.read_text())
        assert a['url']==url and a['sha256']==sha(p)
        return gzip.decompress(p.read_bytes())
    if not live:raise FileNotFoundError(j)
    d=requests.get(url,timeout=(15,85))
    d.raise_for_status()
    assert len(d.content)>10000
    raw=d.content
    p.write_bytes(gzip.compress(raw,mtime=0))
    j.write_text(json.dumps(dict(url=url,fetched=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_bytes=len(raw),raw_sha256=hashlib.sha256(raw).hexdigest(),sha256=sha(p)),indent=2))
    return raw
def acquire(live):
    S.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    def fetch(t):
        name,url=t
        b=getfile(name,url,live)
        if name.startswith('loc'):
            print(name,len(b),b.count(b'<tr>'),flush=True);return
        z=pd.read_csv(io.BytesIO(b),skipinitialspace=True,low_memory=False)
        print(name,z.shape,list(z.columns),flush=True)
        if name=='spectra':
            print(z['Creation date'].max(),z['IAU name'].str.contains('2024',na=False).sum())
        else:print(z.discoverydate.max(),z.lastmodified.max() if 'lastmodified' in z else '')
    sources=[('early','https://raw.githubusercontent.com/sbrriver/sift/5d7fcbf95/only%20sn%20-%20tns_public_objects.csv'),
             ('spectra','https://raw.githubusercontent.com/sidchaini/Death-and-Taxes/f881372c3/all_wiserep_spectra.csv'),
             ('loc2024','https://www.rochesterastronomy.org/sn2024/snlocations.html')]
    with ThreadPoolExecutor(2) as w:list(w.map(fetch,sources))
if __name__=='__main__':acquire('live' in sys.argv)
