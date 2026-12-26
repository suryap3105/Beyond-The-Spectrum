"""Frozen threshold choice and matched parent-level metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_curve
from scipy.stats import beta
from v98_frontier import choose,frontier
from v99_protocol import CL,SEED

def decisions(p,supported,threshold):
    d=np.where(p[:,2]>=threshold,2,p[:,:2].argmax(1))
    return np.where(supported,d,-1)

def metrics(y,p,d):
    n=len(y);pos=y==2;tp=int(((d==2)&pos).sum());fp=int(((d==2)&~pos).sum())
    recall=tp/pos.sum() if pos.any() else np.nan;fpr=fp/(~pos).sum() if (~pos).any() else np.nan
    denom=.083*recall+.917*fpr
    loss=-np.log(p[np.arange(n),y].clip(1e-15));out=dict(n=n,Ibc=int(pos.sum()),TP=tp,FP=fp,abstained=int((d<0).sum()),recall=recall,FPR=fpr,
         precision_083=.083*recall/denom if denom>0 else np.nan,log_loss=loss.mean())
    aps=low=std=np.nan
    if pos.any() and (~pos).any():
        aps=average_precision_score(pos,p[:,2]);w=np.where(pos,.083/pos.mean(),.917/(1-pos.mean()))
        std=average_precision_score(pos,p[:,2],sample_weight=w);x,r,_=roc_curve(pos,p[:,2],drop_intermediate=False);low=r[x<=.02].max()
    out.update(AP=aps,AP_083=std,low=low,balanced_loss=np.mean([loss[y==k].mean() for k in range(3) if (y==k).any()]),
        macro_F1=np.mean([2*((d==k)&(y==k)).sum()/max(1,(d==k).sum()+(y==k).sum()) for k in range(3)]))
    for k,c in enumerate(CL):out[c+"_recall"]=np.mean(d[y==k]==k) if (y==k).any() else np.nan
    for k,c in enumerate(CL[:2]):
        ix=(y==k)|pos
        out[c+"_boundary_AP"]=average_precision_score(pos[ix],p[ix,2]/(p[ix,2]+p[ix,k]).clip(1e-12)) if pos.any() and (y==k).any() else np.nan
    return out

def paired(frame,other,n=500):
    frame=frame.sort_values("object_id");other=other.set_index("object_id").loc[frame.object_id]
    y=frame.truth.map(CL.index).to_numpy()
    rng=np.random.default_rng(SEED);a=frame[CL].values;b=other[CL].values
    da=frame.decision.map({**dict(zip(CL,range(3))),"abstain":-1}).values;db=other.decision.map({**dict(zip(CL,range(3))),"abstain":-1}).values
    strata=[np.flatnonzero(y==k) for k in np.unique(y)]
    keys=["AP","low","balanced_loss","log_loss","macro_F1"];deltas=[]
    for _ in range(n):
        ix=np.concatenate([rng.choice(s,len(s)) for s in strata]);u=metrics(y[ix],a[ix],da[ix]);v=metrics(y[ix],b[ix],db[ix])
        deltas.append([u[k]-v[k] for k in keys])
    q=np.nanquantile(deltas,[.025,.975],axis=0)
    return {k+"_"+side:float(q[i,j]) for i,side in enumerate(["lo","hi"]) for j,k in enumerate(keys)}
