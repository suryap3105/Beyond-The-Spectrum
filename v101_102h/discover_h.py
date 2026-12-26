"""Find public photometry and classification tables from two survey releases."""
from pathlib import Path
import requests,hashlib,json,re
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
S=D/'sources';S.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock():
    p=D/'plan.sha256'
    if not p.exists():p.write_text(sha(D/'plan.json')+'\n')
    assert p.read_text().strip()==sha(D/'plan.json')
def get(t):
    key,url=t
    try:
        out=S/(key+'.html')
        if not out.exists():
            r=requests.get(url,timeout=24);r.raise_for_status()
            assert len(r.content)>500;out.write_bytes(r.content)
        html=out.read_text(encoding='utf8',errors='replace')
        links=[urljoin(url,a) for a in re.findall(r"""href\s*=\s*['"]([^'"]+)""",html,re.I)]
        print(key,len(html),[u for u in links if re.search('photometry|tar|snana|catalog|candidate|smp|spectra|txt',u,re.I)][:20],flush=True)
    except Exception as e:print(key,str(e)[:250],flush=True)
if __name__=='__main__':
    lock()
    targets=[('csp','https://csp.obs.carnegiescience.edu/data'),('sdss','https://data.sdss.org/sas/dr10/boss/papers/supernova/'),('mirror','https://dev-mirror.sdss.org/sas/dr10/boss/papers/supernova/'),('spec','https://arxiv.org/abs/2302.11303')]
    with ThreadPoolExecutor(3) as pool:list(pool.map(get,targets))
