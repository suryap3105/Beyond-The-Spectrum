"""Object bootstrap with tied-score blocks and matched draws across columns."""
import numpy as np
from scipy.stats import norm
from common import SEED, REP, CFG

CAP = CFG["max_fpr_numerator"]/CFG["max_fpr_denominator"]
def wilson(x,n):
    if n==0:
        return np.nan,np.nan
    if not 0<=x<=n:
        raise ValueError("invalid proportion")
    p=x/n
    z=norm.ppf(.975)
    c=(p+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,c-w),min(1,c+w)
def newcombe(x,n,y,m):
    l,h=wilson(x,n)
    a,b=wilson(y,m)
    p,q=x/n,y/m
    return p-q-np.hypot(p-l,b-q),p-q+np.hypot(h-p,q-a)
def fmt(value,ci):
    return f"{value:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
def prop(x,n):
    return f"{x}/{n} "+fmt(x/n,wilson(x,n)) if n else "undefined"
def interval(v):
    return np.nanpercentile(v,[2.5,97.5])
def ranks(y,s,w,kind):
    order=np.argsort(-s,kind="stable")
    ends=np.r_[s[order][:-1]!=s[order][1:],True]
    y=y[order]
    w=w[:,order]
    pos=np.cumsum(w*y,axis=1)[:,ends]
    total=np.cumsum(w,axis=1)[:,ends]
    neg=total-pos
    with np.errstate(divide="ignore",invalid="ignore"):
        p=pos/pos[:,[-1]]
        f=neg/neg[:,[-1]]
        dp=np.diff(p,axis=1,prepend=0)
        df=np.diff(f,axis=1,prepend=0)
        if kind=="AP":
            ans=(dp*np.divide(pos,total,out=np.zeros_like(p),where=total!=0)).sum(axis=1)
        elif kind in ("AUC","pAUC"):
            width=df if kind=="AUC" else np.clip(CAP-(f-df),0,df)
            slope=np.divide(dp,df,out=np.zeros_like(p),where=df>0)
            ans=((p-dp+.5*width*slope)*width).sum(axis=1)
            if kind=="pAUC":
                ans=.5*(1+(ans-.5*CAP**2)/(CAP-.5*CAP**2))
        else:
            raise ValueError(kind)
    ans[(pos[:,-1]==0)|(neg[:,-1]==0)]=np.nan
    return ans
def boot(y,s,kind="AP",seed=SEED,n=REP):
    y=np.asarray(y,dtype=int)
    s=np.asarray(s,dtype=float)
    assert y.ndim==1 and len(y)==len(s) and set(y)=={0,1} and np.isfinite(s).all()
    rng=np.random.default_rng(seed)
    out=[ranks(y,s,np.ones((1,len(y)),int),kind)]
    for i in range(0,n,64):
        count=min(64,n-i)
        idx=rng.integers(0,len(y),(count,len(y)))
        w=np.bincount((idx+np.arange(count)[:,None]*len(y)).ravel(),minlength=count*len(y)).reshape(count,-1)
        out.append(ranks(y,s,w,kind))
    return np.concatenate(out)
def estimate(v):
    return fmt(v[0],interval(v[1:]))
