"""Pin historical, public training evidence. No requests contain local object data."""
from pathlib import Path
import hashlib,requests,json,sys
from datetime import datetime,timezone
P=Path(__file__).resolve().parent/"sources"; P.mkdir(exist_ok=True)
links={"wise.csv":"https://raw.githubusercontent.com/sidchaini/Death-and-Taxes/729ad16246c7d1675e529e80fd1439fbeb596499/all_wiserep_spectra.csv","training.csv":"https://raw.githubusercontent.com/VTDA-Group/superphot-plus/a3d0dd20618dbb8ef923a99e531b841e59205cd2/data/training_set.csv","tests.csv":"https://raw.githubusercontent.com/VTDA-Group/superphot-plus/a3d0dd20618dbb8ef923a99e531b841e59205cd2/tests/data/training_set.csv"}
def fetch(name,url,sha):
    f=P/name
    if not f.exists():
        d=requests.get(url,timeout=(12,90))
        d.raise_for_status()
        content=d.content
    else:content=f.read_bytes()
    got=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\x00'+content).hexdigest()
    if got!=sha:raise ValueError(name)
    if not f.exists():f.write_bytes(content)
    return hashlib.sha256(content).hexdigest()
if __name__=="__main__":
    out={}
    for name,url in links.items():
        a=url.split("/")
        slug="/".join(a[3:5]);rev=a[5];rel="/".join(a[6:])
        api="https://api.github.com/repos/"+slug
        co=requests.get(api+"/git/trees/"+rev+"?recursive=1",timeout=25).json()
        sha=next(i['sha'] for i in co["tree"] if i['path']==rel)
        digest=fetch(name,url,sha)
        resp=requests.get(api+"/commits?until=2024-12-31T00:00:00Z&per_page=1",timeout=25)
        resp.raise_for_status()
        log=resp.json()[0]
        print(slug,log['sha'],rev,log['commit']['tree']['sha'],co['sha'],flush=True)
        assert log['sha']==rev
        if log['commit']['tree']['sha']!=co['sha']:
            co2=requests.get(api+"/git/trees/"+log['commit']['tree']['sha']+"?recursive=1",timeout=25).json()
            assert next(i['sha'] for i in co2["tree"] if i['path']==rel)==sha
        stamp=log['commit']['committer']['date']
        assert stamp<"2024-12-31"
        out[name]=dict(url=url,commit_time=stamp,commit=rev,blob=sha,sha256=digest)
        print(name,stamp,digest,flush=True)
    (P/'records.json').write_text(json.dumps(out,indent=2))
