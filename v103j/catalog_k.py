from archive_k import *
import tarfile
def vz(key,src,live=False,count='10000'):
    return fetch(key,'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',{'-source':src,'-out.max':count,'-out.all':''},live=live).decode('latin1')
def main(live):
    def job(task):
        k,src,count=task
        try:
            if k=='pub':
                raw=fetch(k,'https://arxiv.org/src/2008.04921',live=live)
                with tarfile.open(fileobj=io.BytesIO(raw)) as t:print([(f.name,f.size) for f in t if f.name.endswith(('.tex','.dat','.txt','.csv'))][:18])
            else:
                r=vz(k,src,live,count);print(k,len(r),[s[:110] for s in r.splitlines() if 'ERROR' in s or '#Table' in s or s and not s.startswith('#')][:6])
        except Exception as ex:print(k,str(ex)[:100])
    with ThreadPoolExecutor(3) as pool:list(pool.map(job,[('pub','',''),('cfa_ps','J/ApJ/905/94','10000'),('cfa_ps2','J/ApJ/905/93','10000'),('cfa_gl','VII/281/glade2','3')]))
if __name__=='__main__':main('live' in sys.argv)
