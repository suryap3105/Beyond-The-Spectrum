"""Exploratory six-night branch, conditional on original F0 and the branch design."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from models import candidate_fits,resample,decisions,SEED,assess
from study import opened,areas,get_controls,O
from sparse import sparse_x

def init():
    global X,Y,R,J,P,D,M
    h,X,Y,R,te=opened()
    X=sparse_x(h,X,np.sort(np.concatenate(R)))
    j=areas(h,te,Y)["enrolled"]
    p,d=get_controls(h,te)["F0"]
    J=te[j]
    P,D=p[j],d[j]
    M=(D<0)&h.ok_gr.to_numpy()[J]

def fit(i):
    rng=np.random.default_rng(SEED+5400+i)
    roles=tuple(resample(rng,Y,r) for r in R)
    model=next(candidate_fits(X,Y,roles,["gr"],seed=SEED+i,strengths=[.5]))[0]
    p,d=P.copy(),D.copy()
    p[M]=model.predict(X,J[M])
    d[M]=decisions(p[M],model.cut)
    use=resample(rng,Y[J],np.arange(len(J)))
    t=Y[J[use]]
    met=assess(t,p[use],d[use])
    ref=assess(t,P[use],D[use])
    return dict(draw=i,cut=model.cut,added_TP=met["TP"]-ref["TP"],added_FP=met["FP"]-ref["FP"],
                gain_recall=met["recall"]-ref["recall"],gain_FPR=met["FPR"]-ref["FPR"],**met)

if __name__=="__main__":
    with ProcessPoolExecutor(4,initializer=init) as pool:
        a=pd.DataFrame(pool.map(fit,range(500),chunksize=5))
    a.to_csv(O/"branch_bootstrap.csv",index=False)
    print(a[["added_TP","added_FP","gain_recall","gain_FPR","recall","FPR"]].quantile([.025,.5,.975]))
