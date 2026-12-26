"""Fit the conventional comparator on full and thinned data without outcome access."""
import hashlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import villar
from cohorts import ROOT, RESULT

def rng_for(key):
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16))

def thin(x,parent):
    keep=rng_for('35%/'+parent).random(len(x))>=.35
    keep[0]=True
    return x[keep]

def fit_parent(parent,x):
    fits=[]
    for b in range(2):
        t,_,f,e=x[x[:,1]==b].T
        fits.append(villar.fit(t-x[0,0],f,e))
    return dict(parent=parent,blue_status=fits[0].status,red_status=fits[1].status,
                **villar.combine(*fits))

def fit_pair(parent,x,later):
    out=fit_parent(parent,x)
    return out,fit_parent(parent,thin(x,parent)) if later else None

def inputs():
    p=pd.read_csv(RESULT/'parents.csv')
    d=pd.read_parquet(ROOT/'data/detections.parquet')
    groups={k:g[['mjd','band','flux','sigma']].to_numpy() for k,g in d.groupby('parent',sort=False)}
    return p,groups

def main():
    p,groups=inputs()
    pairs=Parallel(n_jobs=5,verbose=6,batch_size=32)(
        delayed(fit_pair)(r.parent,groups[r.parent],r.status=='later') for r in p.itertuples())
    for key,rows in zip(['base','thin'],zip(*pairs)):
        out=pd.DataFrame([r for r in rows if r is not None])
        out.to_csv(RESULT/f'fits_{key}.csv',index=False)
        print(key, out.blue_status.value_counts(),out.red_status.value_counts())

if __name__=='__main__':
    main()
