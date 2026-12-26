"""Additional views on frozen detections. Run from the study root via python -m spectral.observing."""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from fits import inputs, fit_parent, rng_for
from features import shape

def alternate(parent,x,training):
    dt=x[:,0]-x[0,0]
    def calc(tag,y):
        v=fit_parent(parent,y)
        return dict(parent=parent,view=tag,**shape(y),
                    **{'v_'+k:w for k,w in v.items() if k!='parent' and not k.endswith('_status')})
    if training:
        for j,frac in enumerate([.15,.25,.35,.45]):
            rng=rng_for(f'augment/{parent}/{j}')
            keep=rng.random(len(x))>=frac
            keep[0]=True
            y=x[keep].copy()
            y[:,2]=np.maximum(y[:,3],rng.normal(y[:,2],y[:,3]))
            yield calc('aug'+str(j),y)
    else:
        # Retain the discovery. The blackout applies to all visits of a survey at once.
        mask=(np.floor(x[:,0])%21>=7)
        for tag,keep in [('blackout',mask),('depth',x[:,2]>=8*x[:,3]),
                         ('red_only',x[:,1]==1),('day30',dt<=30)]:
            keep[0]=True
            yield calc(tag,x[keep])
        for j in range(5):
            keep=rng_for(f'loss/{parent}/{j}').random(len(x))>=.35
            keep[0]=True
            yield dict(parent=parent,view='loss'+str(j),**shape(x[keep]))

def worker(p,x,training):
    return list(alternate(p,x,training))

if __name__=='__main__':
    p,groups=inputs()
    for survey in ['ATLAS','ZTF']:
        q=p[(p.survey==survey)&p.status.isin(['train','later'])]
        dest=Path(f'tmp/extra_{survey}.parquet')
        with parallel_config(backend='loky',inner_max_num_threads=1):
            rows=Parallel(n_jobs=5,verbose=6,batch_size=16)(
                delayed(worker)(r.parent,groups[r.parent],r.status=='train') for r in q.itertuples())
        out=pd.DataFrame([row for g in rows for row in g])
        orig=pd.read_parquet('data/views.parquet').set_index(['parent','view'])
        aug=out[out.view.str.startswith('aug')].set_index(['parent','view'])
        cols=[k for k in orig if k.startswith(('obs_','shape_'))]
        np.testing.assert_allclose(aug[cols],orig.loc[aug.index,cols],equal_nan=True)
        out.to_parquet(dest,index=False)
        print(dest,len(out),flush=True)
