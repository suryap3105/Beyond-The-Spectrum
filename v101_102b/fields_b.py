"""Lookup fields for recorded trigger references. No sky inference for missing fields."""
from lookup_b import *
def data():
    blocks=[];parts=[]
    for r,s in [(R,S/'tap'),(R/'more',S/'more')]:
        x=df(r/'requests.csv')
        F.S=s
        frame=retrieve(x,False)
        blocks.append(x);parts.append(frame)
    z=pd.concat(blocks)
    assert z.index.is_unique and z.parent.is_unique
    return z,{k:pd.concat([p[k] for p in parts],ignore_index=True) for k in parts[0]}
def fields(ids,live):
    F.S=S/'fields';F.S.mkdir(exist_ok=True)
    def fetch(j):
        batch=ids[j:j+48]
        assert all(re.fullmatch(ZTF,t) for t in batch)
        q="SELECT DISTINCT r.oid, r.rfid, r.fid, r.field FROM ztf.reference AS r JOIN ztf.detection AS d ON (r.oid=d.oid AND r.candid=d.candid) WHERE d.mjd < 60675 AND r.oid IN ("+','.join("'"+k+"'" for k in batch)+")"
        out=F.csv(q,f'field_{j:04}',live)
        assert set(out.oid)<=set(batch)
        return out
    with ThreadPoolExecutor(2) as w:a=list(w.map(fetch,range(0,len(ids),48)))
    d=pd.concat(a,ignore_index=True)
    d.to_csv(R/'references.csv',index=False)
    print('Objects with a field link',d.oid.nunique(),flush=True)
if __name__=='__main__':
    z,a=data();fields(sorted(z.index),'live' in sys.argv)
