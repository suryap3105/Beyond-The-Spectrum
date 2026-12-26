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
PRE=R/'v101_102i_validation'
import io,tarfile
from urllib.parse import quote
def tree(repo,live=False):
    t=json.loads(fetch(repo.split('/')[1]+'_list','https://api.github.com/repos/'+repo+'/git/trees/HEAD',dict(recursive='1'),live=live))
    assert not t['truncated'];return t
def file(repo,key,live=False):
    t=tree(repo,live);row=next(r for r in t['tree'] if r['path']==key)
    assert row['type']=='blob'
    raw=fetch('file_'+row['sha'],'https://raw.githubusercontent.com/'+repo+'/'+t['sha']+'/'+quote(key),live=live)
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==row['sha']
    return raw
def paper(code,live=False):
    raw=fetch('arxiv'+code,'https://arxiv.org/src/'+code,live=live)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {f.name:t.extractfile(f).read().decode('latin1') for f in t if f.isfile() and f.name.endswith(('.tex','.txt','.dat')) and f.size<3500000}
def run(live):
    lock()
    for repo in ['asmuzsoy/beams_ext','fedhere/GPSNtempl']:
        try:
            t=tree(repo,live)
            print(repo,len(t['tree']),[x['path'] for x in t['tree'] if x['path'].count('/')==0][:23])
        except Exception as e:print(str(e)[:148])
    for code in ['2605.28922','2405.01672','2602.13036']:
        try:print(code,list(paper(code,live))[:10])
        except Exception as e:print(code,str(e)[:145])
if __name__=='__main__':run('live' in sys.argv)
