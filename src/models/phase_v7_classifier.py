"""Regularized family and pairwise classifiers on measured posterior feature draws."""
import numpy as np
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from src.models.phase_v7_features import GROUPS,NAMES

PAIRS=[(0,1),(0,2),(1,2)]
BANK={"A1":["shape"],"A2":["shape","color"],"A3":["shape","color","gradient"],
      **{name:["shape","color","gradient","timing"] for name in ["A4","A5","A6","A8","A9"]}}


def summary(x):
    finite=np.isfinite(x)
    n=finite.sum(1)
    av=np.nansum(x,axis=1)/np.maximum(n,1)
    av[n<x.shape[1]/2]=np.nan
    return av


def take(bank,variant):
    mode=0 if variant in ("A1","A2","A3","A4") else 1
    keep=np.array([g in BANK[variant] for g in GROUPS])
    return bank[:,mode][:,:,keep]


def moments(x):
    av=summary(x)
    supported=np.isfinite(av)
    centered=np.where(np.isfinite(x)&supported[:,None,:],x-np.nan_to_num(av)[:,None,:],0)
    error=np.einsum("nsf,nsg->nfg",centered,centered)/(x.shape[1]-1)
    return np.nan_to_num(av),supported,error


def design(x):
    av,support,u=moments(x)
    sd=np.diagonal(u,axis1=1,axis2=2)
    return np.c_[av/np.sqrt(1+sd),support.astype(float)]


def fit(bank,y,variant,c):
    x=take(bank,variant)
    av=summary(x)
    # Learn centering and scale from unique training objects with supported values.
    center=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in av.T])
    scale=np.sqrt(np.nansum((av-center)**2,axis=0)/np.maximum(1,np.isfinite(av).sum(0)))
    scale=np.where(scale>1e-5,scale,1.)
    x=np.clip((x-center)/scale,-6,6)
    prior=(np.bincount(y,minlength=3)+1)/(len(y)+3)
    model=dict(variant=variant,center=center,scale=scale,prior=prior)
    if variant=="A6":
        av,ok,err=moments(x)
        mu=np.stack([av[y==k].sum(0)/(ok[y==k].sum(0)+3) for k in range(3)])
        # Missing coordinates contribute no pairwise sample covariance.
        cov=[]
        for k in range(3):
            mask=ok[y==k].astype(float); diff=(av[y==k]-mu[k])*mask
            cov.append((diff.T@diff)/np.maximum(1,mask.T@mask-1))
        pool=np.average(cov,weights=np.bincount(y),axis=0)
        sig=[]
        for sample in cov:
            s=.15*sample+.20*pool+.65*np.diag(np.maximum(np.diag(pool),.25))
            vals,vecs=np.linalg.eigh(s)
            sig.append((vecs*np.maximum(vals,.12))@vecs.T)
        return dict(model,mu=mu,sigma=np.array(sig))
    xx=design(x)
    if variant=="A9":
        model["pca"]=PCA(n_components=6,svd_solver="full").fit(xx)
        xx=model["pca"].transform(xx)
    if variant=="A8":
        model["heads"]=[]
        for i,j in PAIRS:
            sel=(y==i)|(y==j)
            model["heads"].append(LogisticRegression(C=c,max_iter=400).fit(xx[sel],y[sel]))
    else:
        model["head"]=LogisticRegression(C=c,max_iter=400).fit(xx,y)
    return model


def logits(model,bank,drop=()):
    variant=model["variant"]
    x=take(bank,variant).copy()
    labels=[g for g in GROUPS if g in BANK[variant]]
    x[:,:,np.isin(labels,drop)]=np.nan
    x=np.clip((x-model["center"])/model["scale"],-6,6)
    av,ok,u=moments(x)
    if variant=="A6":
        out=np.tile(np.log(model["prior"]),(len(x),1))
        for a in range(len(x)):
            ix=np.ix_(ok[a],ok[a])
            if not ok[a].any(): continue
            for k in range(3):
                cov=model["sigma"][k][ix]+u[a][ix]
                diff=(av[a]-model["mu"][k])[ok[a]]
                out[a,k]-=.5*(np.linalg.slogdet(cov)[1]+diff@np.linalg.solve(cov,diff))
        return out
    xx=design(x)
    if "pca" in model: xx=model["pca"].transform(xx)
    if "heads" in model:
        out=np.zeros((len(x),3))
        for (i,j),head in zip(PAIRS,model["heads"]):
            odds=head.decision_function(xx)
            out[:,i]-=odds/3;out[:,j]+=odds/3
    else: out=model["head"].decision_function(xx)
    out[~ok.any(1)]=np.log(model["prior"])
    return out


def predict(model,bank,drop=()):
    return softmax(logits(model,bank,drop)/model["temperature"],axis=1)
