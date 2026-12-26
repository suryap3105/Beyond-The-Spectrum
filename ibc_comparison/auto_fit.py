"""Deterministic physical feature extraction. This stage has no access to class columns."""
from auto_data import OUT,pd,np,joblib
from extend_features import one,EMPTY,validate
from precision_refine import compute
from precision_templates import one as template
from fit_bank import features
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
import time
def episode(v,ext,z):
    ext=np.asarray(ext,float)
    tables=[features(validate(v,day),'ZTF',ext,z,27.5) for day in (30,60,90)]
    full=tables[-1]
    free={k[5:]:x for k,x in full.items() if k.startswith('free_')}
    fixed={k[6:]:x for k,x in full.items() if k.startswith('known_')} or free
    return (*tables,template(v,ext,z),compute(v,ext,z),one(v,ext,z,EMPTY,fixed),one(v,ext,np.nan,EMPTY,free))

def run():
    p=pd.read_parquet(OUT/'info.parquet')
    c,_=joblib.load(OUT/'photometry.joblib')
    names=['30','60','90','sed','refit','fixed','free']
    old={}
    if (OUT/'keys.json').exists():
        import json,hashlib
        keys=json.loads((OUT/'keys.json').read_text())
        for name in names:old[name]=pd.read_parquet(OUT/f'fit_{name}.parquet')
        assert all(keys[k]==hashlib.sha256(c[k].tobytes()+p.loc[k,['ext0','ext1','z']].to_numpy(float).tobytes()).hexdigest() for k in keys)
        p=p.drop(index=list(keys))
        if not len(p):return
    start=time.monotonic()
    import auto_fit
    with Parallel(n_jobs=1 if len(p)<250 else 3,batch_size=12,verbose=5) as pool:
        values=pool(delayed(auto_fit.episode)(c[k],[r.ext0,r.ext1],r.z) for k,r in p.iterrows())
    for name,vals in zip(names,zip(*values)):
        d=pd.DataFrame(vals,index=p.index)
        if name in old:d=pd.concat([old[name],d]).loc[list(c)]
        assert d.index.is_unique and not np.isinf(d.values).any()
        d.to_parquet(OUT/f'fit_{name}.parquet')
        print(name,d.shape,round(time.monotonic()-start,1),flush=True)
    import json,hashlib
    info=pd.read_parquet(OUT/'info.parquet')
    (OUT/'keys.json').write_text(json.dumps({k:hashlib.sha256(c[k].tobytes()+info.loc[k,['ext0','ext1','z']].to_numpy(float).tobytes()).hexdigest() for k in c}))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
