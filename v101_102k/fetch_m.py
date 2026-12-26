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
            r=requests.post(url,json=params,timeout=(10,40)) if post else requests.get(url,params=params,timeout=(10,55))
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
    spec=[('tns26','https://api.ztf.fink-portal.org/api/v1/resolver',dict(resolver='tns',name='SN 2026',nmax=200000),True),
          ('osc','https://raw.githubusercontent.com/astrocatalogs/sne-lists/master/catalog.min.json',None,False),
          ('asiago','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',{'-source':'B/sn','-out.max':'50000','-out.all':'1'},False),
          ('glade','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',{'-source':'VII/281/glade2','-out':'RAJ2000,DEJ2000,Dist,z,Bmag,Flag2,PGC','-out.max':'1500000','Flag1':'G','Flag2':'3','z':'0.003..0.12'},False),
          ('glade_doc','https://cdsarc.cds.unistra.fr/ftp/VII/281/ReadMe',None,False),
          ('logs','https://www.rochesterastronomy.org/sn2026/upd26.html',None,False)]
    def download(arg):
        try:
            raw=fetch(*arg,live=live,minimum=400)
            print(arg[0],len(raw),raw[:75],flush=True)
        except Exception as e:print(arg[0],str(e)[:150],flush=True)
    with ThreadPoolExecutor(3) as w:list(w.map(download,spec))
if __name__=='__main__':run('live' in sys.argv)
