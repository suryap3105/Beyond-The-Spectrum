"""Post hoc / exploratory. No label or outcome access. Run from manuscript_v3."""
from pathlib import Path
import numpy as np, ast, time, json, yaml, warnings
from scipy.special import ndtri,ndtr
from dynesty import NestedSampler
from concurrent.futures import ProcessPoolExecutor
D=Path('../host_dev')
C=D/'confirmation'
out=Path('.tmp/ns')
src=(C/'nested.py').read_text().split('def fit(job):')[1].split('def benchmark')[0]
assert src.count('nlive=50')==1
src=src.replace('nlive=50','nlive=200').replace("Path('.temp/","Path('../host_dev/.temp/").replace('calls=int(s.ncall)','calls=int(s.ncall),niter=int(s.results.niter),logzerr=float(s.results.logzerr[-1])')
exec('def fit(job):'+src)
def one(job):
    fn=out/(str(job[0])+'.npz')
    if not fn.exists():
        with warnings.catch_warnings(record=True) as w:
            i,y,r=fit(job)
        assert np.isfinite(y).all()
        np.savez(fn,y=y,warn=len(w),**r)
    return job[0]
if __name__=='__main__':
    import pandas as pd
    out.mkdir(exist_ok=True)
    df=pd.read_parquet(C/'prefix/lightcurves.parquet')
    ids=np.sort(np.random.default_rng(1472028).choice(2029,300,replace=False))
    jobs=[(i,d[['t','band','flux','sigma']].to_numpy()) for i,d in df[df.idx.isin(ids)].groupby('idx')]
    assert len(jobs)==300
    with ProcessPoolExecutor(8) as pool:
        for k,i in enumerate(pool.map(one,jobs)):
            if k%20==0:print(k+1,time.ctime(),flush=True)
    import lightgbm as lgb
    model=lgb.Booster(model_file=str(C/'nested.txt'))
    t=pd.read_csv(C/'nested_transform.csv',index_col=0)
    mu=t['mean'].to_numpy('float32')
    sd=t.sd.to_numpy('float32')
    rows=[]
    for i in ids:
        row=dict(idx=i)
        for j,p in [(50,D/'.temp/nested_test'),(200,out)]:
            with np.load(p/(str(i)+'.npz')) as w:
                y=w['y']
                if j==200:row.update({k:w[k].item() for k in ['niter','calls','warn','logzerr']})
            z=y[np.random.default_rng([42,int(i)]).integers(0,len(y),1000)].copy()
            z[:,[0,2,4,5,6]]=10**z[:,[0,2,4,5,6]]
            z[:,[7,8,9,11,12,13]]=10**z[:,[7,8,9,11,12,13]]*z[:,[0,1,2,4,5,6]]
            z[:,10]+=z[:,3]
            row['NS'+str(j)]=model.predict((z.astype('float32')-mu)/sd,num_threads=2)[:,1].mean()
        rows.append(row)
    r=pd.DataFrame(rows)
    np.testing.assert_allclose(r.NS50,pd.read_parquet(C/'lock/ungated.parquet').nested.iloc[ids],rtol=1e-10)
    r.to_csv('release/results/ns.csv',index=False)
    print(r.describe().to_string())
