import numpy as np
from scipy.special import ndtri,ndtr
from sklearn.metrics import roc_auc_score
from functools import lru_cache
from rank_solver import *
from exact_reference import allocation
sys.path.insert(0,str(D.parent/"observation_aware_v05"))
import stats5 as prior

SCENARIOS=("equal","large","small","mixed","giant","split","merge","missing_host","survey","processing",
           "temporal","ties","subtype_drift","missing_data","combined","independent","cross_window")
BAD={"split","survey","processing","temporal","subtype_drift","combined","cross_window"}
@lru_cache(None)
def inputs(n,s):
    if s not in SCENARIOS:raise ValueError(s)
    count=n-50 if s in ("missing_data","combined") else n
    layout={"giant":"giant","merge":"iid","independent":"iid"}.get(s,"unequal")
    b=pattern(count,layout)
    risk=allocation(b,s if s in ("small","large","mixed") else "equal")
    q=np.repeat(np.array(list(map(float,risk))),b)[:,None]
    ids=np.repeat(np.arange(len(b)),b)
    u=2 if s in ("missing_host","combined") else 0
    visible=pattern(count,{"split":"iid","merge":"ten","combined":"iid"}.get(s,layout))
    # Keep every unresolved row outside the resolved size vector.
    if u:
        # Remove the last two calibration observations from the resolved vector.
        vs=pattern(count,"iid" if s=="combined" else layout)
        visible=tuple(map(int,np.bincount(np.repeat(np.arange(len(vs)),vs)[:-u])))
    diagnostic,_=compare(visible,u,True)
    safe,_=compare(visible,u,s not in BAD)
    return ids,q,diagnostic,safe,u

def pair(z,r):
    z[:,1]=r*z[:,0]+np.sqrt(1-r*r)*z[:,1]
    return z
def calibrate(z,q):
    # Piecewise uniform conditional quantiles. The event-weighted mixture is exactly uniform.
    if np.all(q==v.LIMIT):return z
    a=ndtr(z)
    lo=a*(1-v.LIMIT)/np.maximum(1-q,1e-200)
    hi=1-v.LIMIT+(a-1+q)*v.LIMIT/np.maximum(q,1e-200)
    return ndtri(np.clip(np.where(a<=1-q,lo,hi),1e-15,1-1e-15))

def draw(n,s,i):
    rng=lambda j:np.random.default_rng([6017,n,i,j])
    ids,q,diagnostic,safe,u=inputs(n,s)
    m=len(ids);nn=2200;np_=180
    c=np.sqrt(.65)*rng(1).normal(size=(m,2))[ids]+np.sqrt(.35)*rng(2).normal(size=(m,2))
    test=rng(3).normal(size=(nn,2))
    if s in ("survey","combined","cross_window"):
        a=rng(10).normal(size=(1,2));b=rng(11).normal(size=(1,2)) if s=="survey" else a
        c=np.sqrt(.8)*c+np.sqrt(.2)*a;test=np.sqrt(.8)*test+np.sqrt(.2)*b
    if s in ("processing","combined","cross_window"):
        batch=rng(12).normal(size=(10,2))
        c=np.sqrt(.7)*c+np.sqrt(.3)*batch[np.arange(m)%10]
        test=np.sqrt(.7)*test+np.sqrt(.3)*batch[np.arange(nn)%10]
    c=calibrate(pair(c,.92),q)
    test=pair(test,.92)
    if s in ("temporal","combined"):
        noise=rng(13).normal(size=nn)
        for j in range(1,nn):noise[j]=.95*noise[j-1]+np.sqrt(1-.95**2)*noise[j]
        test[:,1]=np.sqrt(.75)*test[:,1]+.5*noise+np.linspace(0,.5,nn)
    tags=rng(4).choice(7,nn,p=[.57,.03,.04,.22,.04,.07,.03])
    if s in ("subtype_drift","combined"):test[tags>=2,1]+=.5
    cats=rng(5).choice(5,np_,p=[.30,.30,.15,.10,.15])
    pos=pair(rng(6).normal(size=(np_,2)),.95)
    pos+=ndtri([.18,.7])-ndtri(v.LIMIT)
    pos+=np.array([-.12,-.12,.28,.08,.02])[cats,None]
    if s in ("ties","combined"):c,test,pos=[np.round(z*2)/2 for z in (c,test,pos)]
    x,y=c[:,1],test[:,1];xx,yy=np.sort(x),np.sort(y);pts=np.r_[xx,yy]
    ks=np.max(np.abs(np.searchsorted(xx,pts,"right")/m-np.searchsorted(yy,pts,"right")/nn))
    drift=ks>.08 or abs(np.quantile(x,.99)-np.quantile(y,.99))>.35
    scores=np.vstack([pos,test])
    auc=[roc_auc_score(np.arange(np_+nn)<np_,z,max_fpr=v.LIMIT) for z in scores.T]
    floors=bool(np.all(np.bincount(cats,minlength=5)>=list(v.P["positive_minima"].values())) and len(set(tags))==7)
    results=[]
    for method,k in diagnostic.items():
        verified_rank=safe[method] if s not in BAD and method!="event" else 0
        rec=dict(scenario=s,n=n,observed=m,trial=i,method=method,diagnostic_rank=k,admissible_rank=verified_rank,
                 floors=floors,drift=bool(drift),joint=False,would_pass=False,status="INCOMPLETE",assumptions=s not in BAD)
        if k:
            known=c[:-u] if u and method=="maximum" else c
            cut=np.partition(known,-k,axis=0)[-k]
            h,t=(pos>cut).T;f=test[:,1]>cut[1]
            checks=prior.gate(t,h,f,cats,auc[1]>auc[0])
            would=floors and all(checks)
            rate=t.mean();fp=f.mean()
            rec.update(would_pass=would,joint=bool(verified_rank and would),recall=rate,fp_rate=fp,
                precision=v.precision(rate,fp),paired=rate-h.mean(),ties=int((known[:,1]==cut[1]).sum()),
                checks="".join(str(int(j)) for j in checks),
                status="INCOMPLETE" if not verified_rank or not floors else "MET" if would else "FAIL")
        results.append(rec)
    return results
