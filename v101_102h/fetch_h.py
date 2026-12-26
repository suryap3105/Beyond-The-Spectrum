"""Fetch public survey inputs with provenance. Never unpack archives to disk."""
from discover_h import *
base='https://dev-mirror.sdss.org/sas/dr10/boss/papers/supernova/'
urls={'csp.tar':'https://csp.obs.carnegiescience.edu/data/CSPI_SE_SN_photometry.tar','sdss.dat':base+'sdsssn_master.dat2','spectra.txt':base+'spectroscopy_table.txt','smp.tar.gz':base+'SMP_Data.tar.gz','csp18.html':'https://www.aanda.org/articles/aa/full_html/2018/01/aa30842-17/T1.html','csp23.html':'https://www.aanda.org/articles/aa/full_html/2023/08/aa43376-22/T1.html','csp23full.html':'https://www.aanda.org/articles/aa/full_html/2023/08/aa43376-22/aa43376-22.html'}
def fetch(item):
    k,url=item;p=S/k
    if p.exists():return dict(name=k,link=url,size=p.stat().st_size,sha=sha(p))
    try:
        with requests.get(url,stream=True,timeout=(12,65)) as r:
            r.raise_for_status()
            body=bytearray()
            for b in r.iter_content(262144):
                body+=b
                if len(body)>210000000:raise ValueError('oversize')
        assert len(body)>1000 and (k.endswith('.html') or b'<html' not in body[:300].lower())
        p.write_bytes(body);print(k,len(body),str(body[:95]),flush=True)
        return dict(name=k,link=url,size=len(body),sha=sha(p))
    except Exception as e:
        print(k,str(e)[:160],flush=True);return dict(name=k,link=url,failure=str(e)[:210])
def grab(z,f):
    lock()
    with ThreadPoolExecutor(3) as pool:results=list(pool.map(fetch,z.items()))
    (S/f).write_text(json.dumps(results,indent=2))
if __name__=='__main__':grab(urls,'public.json')
