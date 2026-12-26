"""Download only public survey metadata. Retain provenance and verify offline reuse."""
import sys,hashlib,gzip,json,requests,time,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent;R=D.parent;H=R/'v101_102h';S=D/'sources';S.mkdir(exist_ok=True)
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
    def year(y):
        for name,url,par,post in [
            ('sn','https://api.ztf.fink-portal.org/api/v1/resolver',dict(resolver='tns',name=f'SN {y}',nmax=200000),True),
            ('log',f'https://www.rochesterastronomy.org/sn{y}/upd{y%100}.html',None,False),
            ('bts','https://sites.astro.caltech.edu/ztf/bts/explorer.php',dict(f='s',format='csv',startpeakdate='2026-01-01',endpeakdate='2026-12-16',subsample='all'),False)]:
            if name=='bts' and y!=2026:continue
            try:
                raw=fetch(name+str(y),url,par,post,live,5000);print(y,name,len(raw),flush=True)
            except Exception as ex:print(y,name,str(ex)[:140],flush=True)
    with ThreadPoolExecutor(2) as w:list(w.map(year,[2026,2016,2017]))
if __name__=='__main__':run('live' in sys.argv)
