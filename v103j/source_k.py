"""Download only public survey metadata. Retain provenance and verify offline reuse."""
import sys,hashlib,gzip,json,requests,time,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent;R=D.parent;J=R/'v101_102j';S=D/'sources';S.mkdir(exist_ok=True)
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
            r=requests.post(url,json=params,timeout=(10,90)) if post else requests.get(url,params=params,timeout=(10,55))
            r.raise_for_status();raw=r.content;assert len(raw)>=minimum
            if post:assert isinstance(r.json(),list)
            dest.write_bytes(gzip.compress(raw,mtime=0))
            stamp.write_text(json.dumps(dict(request=spec,hash=sha(dest),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
            return raw
        except Exception as ex:
            if j:raise
            time.sleep(2)

def first(live):
    def job(task):
        key,url=task
        try:
            raw=fetch(key,url,live=live)
            if key=='ps':
                t=json.loads(raw);print(t['title'],[(v['key'],v['size'],v['links']['self']) for v in t['files']])
            else:print(key,len(raw),raw[:90])
        except Exception as ex:print(key,str(ex)[:110])
    tasks=[('glade_meta','https://cdsarc.cds.unistra.fr/ftp/VII/281/ReadMe'),('ps','https://zenodo.org/api/records/3974950'),('ps_meta','https://cdsarc.cds.unistra.fr/ftp/J/ApJ/905/94/ReadMe'),('ps_types','https://cdsarc.cds.unistra.fr/ftp/J/ApJ/905/94/table2.dat')]
    with ThreadPoolExecutor(3) as pool:list(pool.map(job,tasks))
if __name__=='__main__':first('live' in sys.argv)
