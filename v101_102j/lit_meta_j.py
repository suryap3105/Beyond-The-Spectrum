from literature_j import *
def candidates(live):
    def get(k):
        try:
            a=json.loads(fetch('lookup_'+k,'https://api.ztf.fink-portal.org/api/v1/resolver',dict(resolver='tns',name=k,nmax=20000),True,live))
            return k,len(a),str(a[0])[:225] if a and k.endswith('2004') else ''
        except Exception as ex:return k,str(ex)[:75]
    keys=sorted(set('SN '+n[2:6] if n.startswith('SN') else n for n,*_ in select()))
    with ThreadPoolExecutor(2) as pool:
        for r in pool.map(get,keys):print(r,flush=True)
if __name__=='__main__':candidates('live' in sys.argv)
