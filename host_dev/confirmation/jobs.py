from confirmation.nested import *
from concurrent.futures import ProcessPoolExecutor
import pandas as pd, sys
def one(job):
    p,x,i=job
    if not p.exists():
        k,y,r=fit((i,x))
        assert k==i and np.isfinite(y).all()
        with p.with_suffix('.part').open('wb') as f:np.savez(f,y=y,**r)
        p.with_suffix('.part').replace(p)
    return i
def main(stage):
    out=Path('.temp')/('nested_'+stage)
    out.mkdir(exist_ok=True)
    if stage=='dev':
        a=pd.read_csv('a_input/roster.csv')
        ids=a.idx[a.actual_train|a.idx.ge(924)]
        g=pd.read_parquet('a_input/lightcurves.parquet')
    else:
        assert stage=='test'
        g=pd.read_parquet(C/'prefix/lightcurves.parquet')
        ids=g.idx.unique()
    jobs=[(out/f'{i}.npz',r[['t','band','flux','sigma']].to_numpy(),i) for i,r in g[g.idx.isin(ids)].groupby('idx')]
    assert len(jobs)==len(ids)
    t=time.monotonic()
    with ProcessPoolExecutor(9) as pool:
        for k,i in enumerate(pool.map(one,jobs)):
            if k%100==0:print(stage,k+1,len(ids),time.monotonic()-t,flush=True)
    print('complete',stage,time.monotonic()-t)
if __name__=='__main__':main(sys.argv[1])
