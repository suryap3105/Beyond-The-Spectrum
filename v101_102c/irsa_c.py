"""Measure integration time via one CCD quadrant per public ZTF exposure, avoiding duplicate metadata."""
from fetch_c import *
URL='https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci'
def metadata(live,probe=False):
    def job(ab):
        a,b=ab;key='exposures/t'+str(a)
        where=f"obsjd >= {a+2400000.5} and obsjd < {b+2400000.5} and ccdid=1 and qid=1 and filtercode in ('zg','zr')"
        if a<60320:
            where=f"expid >= {(a-57754)*100000} and expid < {(b-57754)*100000} and ccdid=1 and qid=1 and filtercode in ('zg','zr')"
        raw=request(key,URL,live,dict(where=where,columns='obsjd,exptime,field,filtercode,expid'),False,'ibe',1.)
        t=raw.decode()
        assert "QUERY_STATUS = 'OK'" in t
        n=int(re.search(r'RowsRetrieved\s*=\s*(\d+)',t).group(1))
        assert n<100000 and n==sum(1 for l in t.splitlines() if l.strip().startswith('24'))
        if a%200==0 or probe:print(a,b,n,flush=True)
        return n
    windows=[(a,min(a+80,60320)) for a in range(58200,60320,80)]+[(a,min(a+40,int(END))) for a in range(60320,int(END),40)]
    if probe:return job(windows[-2])
    with ThreadPoolExecutor(2) as w:print('Metadata',sum(w.map(job,windows[::-1])),flush=True)
if __name__=='__main__':metadata('live' in sys.argv,'probe' in sys.argv)
