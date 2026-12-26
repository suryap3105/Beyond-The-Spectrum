"""Draft evaluation primitives. Pure data arguments, no access to the study files."""
import itertools
import numpy as np
import pandas as pd
from metrics import SEED, REP, interval, ranks, wilson

def split_plan(rows, start=2024, end=2025):
    if rows.empty or start>end or rows[["parent","oid","peak_year","tns_match","unmatched_exact"]].isna().any().any():
        raise ValueError("Invalid population")
    keys=["parent","peak_year","tns_match","unmatched_exact","family"]
    if (rows.groupby("oid")[keys].nunique(dropna=False)!=1).any().any() or rows.groupby("parent").oid.nunique().max()!=1:
        raise ValueError("An object has ambiguous identities, times, eligibility or labels")
    one=rows.drop_duplicates("oid").set_index("oid")
    if (one.unmatched_exact & ~one.tns_match).any():
        raise ValueError("Contradictory eligibility")
    dev=one.tns_match & one.peak_year.lt(start)
    restricted=one.unmatched_exact & one.peak_year.between(start,end)
    if not dev.any() or not restricted.any():raise ValueError("Empty partition")
    return one.index[dev].sort_values(),one.index[restricted].sort_values()

def before(year):
    return (pd.Timestamp(int(year),1,1)-pd.Timestamp("1858-11-17")).days - 60

def rolling(rows, first_excluded=2024):
    cols=["parent","oid","peak_year","family","mjd"]
    if rows.empty or rows[cols].isna().any().any() or rows.peak_year.ge(first_excluded).any():
        raise ValueError("Expected development observations only")
    g=rows.groupby("parent",sort=True)
    if (g[["oid","peak_year","family"]].nunique()!=1).any().any() or rows.groupby("oid").parent.nunique().max()!=1:
        raise ValueError("Unresolved duplicate or changed label")
    year=g.peak_year.first()
    last=g.mjd.max()
    for valid_year in range(int(year.min())+1,int(year.max())+1):
        test=year.index[year==valid_year]
        if not len(test):continue
        earlier=year<valid_year
        train=year.index[earlier & last.lt(before(valid_year))]
        purge=year.index[earlier & last.ge(before(valid_year))]
        if not len(train):raise ValueError("Empty training fold after observation embargo")
        if rows.loc[rows.parent.isin(test),"mjd"].min()<before(valid_year):
            raise ValueError("Validation extends beyond the allowed pre-peak window")
        yield valid_year,train,test,purge

def operating(y,s,w):
    # Descending values. Use the first maximum to favor the strictest cut.
    order=np.argsort(-s,kind="stable")
    levels=s[order]
    end=np.r_[levels[:-1]!=levels[1:],True]
    tp=np.cumsum(w[:,order]*y[order],axis=1)[:,end]
    called=np.cumsum(w[:,order],axis=1)[:,end]
    positives=tp[:,[-1]]
    with np.errstate(invalid="ignore",divide="ignore"):
        r=tp/positives
        p=tp/called
    ok=(positives[:,0]>0)&(positives[:,0]<called[:,-1])
    out={}
    for key,metric,condition,denom in [("R_at_P50",r,p,positives),("P_at_R50",p,r,called)]:
        valid=(condition>=.5)&np.isfinite(metric)&ok[:,None]
        j=np.where(valid,metric,-1).argmax(axis=1)
        i=np.arange(len(w))
        out[key]=np.where(valid.any(axis=1),metric[i,j],np.nan)
        if valid[0].any():
            out[key+"_cut"]=float(levels[end][j[0]])
            out[key+"_counts"]=(int(tp[0,j[0]]),int(denom[0,j[0] if denom.shape[1]>1 else 0]))
        else:
            out[key+"_cut"]=np.inf
            out[key+"_counts"]=(0,0)
    return out

def moments(y,s,w):
    a=operating(y,s,w)
    for key in ("AP","pAUC"):
        a[key]=ranks(y,s,w,key)
    a["Brier"]=(w@(s-y)**2)/w.sum(axis=1)
    return a

def check(y,s):
    y=np.asarray(y)
    s=np.asarray(s,dtype=float)
    if y.ndim!=1 or s.shape!=y.shape or not len(y) or not set(y)<={0,1} or not np.isfinite(s).all() or s.min()<0 or s.max()>1:
        raise ValueError("Expected binary labels and finite probabilities")
    return y.astype(int),s

def cutoff(y,s):
    y,s=check(y,s)
    return operating(y,s,np.ones((1,len(y)),int))["R_at_P50_cut"]

def calls(y,predicted):
    y,predicted=check(y,predicted)
    if not set(predicted)<={0,1}:raise ValueError("Decisions must be binary")
    tp=int(y@predicted)
    fp=int(predicted.sum())-tp
    fn=int(y.sum())-tp
    info=dict(TP=tp,FP=fp,FN=fn,TN=len(y)-tp-fp-fn,fragile=tp<5)
    for key,n in [("precision",tp+fp),("recall",tp+fn)]:
        info[key]=tp/n if n else np.nan
        info[key+"_low"],info[key+"_high"]=wilson(tp,n)
    return info

def reliability(y,s):
    y,s=check(y,s)
    out=[]
    codes=np.minimum((s*10).astype(int),9)
    for k in range(10):
        mask=codes==k
        n=int(mask.sum())
        x=int(y[mask].sum())
        low,high=wilson(x,n)
        out.append(dict(bin=k,n=n,positive=x,mean=s[mask].mean() if n else np.nan,
                    observed=x/n if n else np.nan,low=low,high=high))
    return pd.DataFrame(out)

def weights(size,seed=SEED,reps=REP):
    rng=np.random.default_rng(seed)
    yield np.ones((1,size),int)
    for start in range(0,reps,32):
        m=min(reps-start,32)
        idx=rng.integers(0,size,(m,size))
        yield np.bincount((idx+np.arange(m)[:,None]*size).ravel(),minlength=m*size).reshape(m,size)

def summarize(x):
    valid=x[1:][np.isfinite(x[1:])]
    supported=len(valid)>=1000 and np.isfinite(x[0])
    low,high=interval(valid) if supported else (np.nan,np.nan)
    return dict(value=x[0],low=low,high=high,valid=len(valid),supported=supported)

def paired(table,reference):
    if not table.columns.is_unique or reference not in table or reference in ("parent","y") or table.parent.duplicated().any() or table.parent.isna().any():
        raise ValueError("Expect one matched prediction per parent per arm")
    table=table.sort_values("parent")
    arms=[k for k in table if k not in ("parent","y")]
    keys=("AP","pAUC","Brier","R_at_P50","P_at_R50")
    draws={k:{v:[] for v in keys} for k in arms}
    conditional={}
    for batch,w in enumerate(weights(len(table))):
        for k in arms:
            y,s=check(table.y,table[k])
            a=moments(y,s,w)
            if batch==0:conditional[k]=a
            for v in keys:draws[k][v].append(a[v])
    out=[]
    for k,v in itertools.product(arms,keys):
        x=np.concatenate(draws[k][v])
        point=summarize(x)
        if v+"_counts" in conditional[k]:
            point["cut"]=conditional[k][v+"_cut"]
            num,den=conditional[k][v+"_counts"]
            point.update(numerator=num,denominator=den)
            point["Wilson_low"],point["Wilson_high"]=wilson(num,den)
        out.append(dict(arm=k,metric=v,comparison="estimate",**point))
        if k!=reference:
            delta=x-np.concatenate(draws[reference][v])
            diff=summarize(delta)
            if diff["supported"]:
                diff["low99"],diff["high99"]=np.nanpercentile(delta[1:],[.5,99.5])
            out.append(dict(arm=k,metric=v,comparison="minus_"+reference,**diff))
    return pd.DataFrame(out)
