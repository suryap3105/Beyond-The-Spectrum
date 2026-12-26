"""Post-audit decision sensitivity. Keep the published probabilities and alter only calls."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from study import O,opened,areas,get_controls,deploy,frame
from models import SEED,CL,assess,cutoff,decisions,split,candidate_fits,resample

def run():
    h,x,y,roles,te=opened()
    train=np.sort(np.concatenate(roles))
    old=(h.Q_D&h.redshift.gt(0)).to_numpy()
    good=h.ok_gr.to_numpy()
    groups=old[train].astype(int)*3+y[train]
    assert np.bincount(groups).min()>=5
    forecast=np.full((len(h),3),np.nan)
    fold=np.full(len(h),-1)
    selected,blind=joblib.load(O/"v10.joblib")
    for k,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(train,groups)):
        r=split(y,train[i],SEED+17*k)
        ix=train[j]
        m,b=[next(candidate_fits(x,y,r,item.head.fields,seed=SEED+k,strengths=[item.strength]))[0]
             for item in (selected,blind)]
        forecast[ix]=deploy(m,b,x,ix,good[ix])[0]
        fold[ix]=k
    assert np.isfinite(forecast[train]).all() and (fold[train]>=0).all()
    t=h.iloc[train][["parent","truth","Q_D"]].copy()
    t[CL]=forecast[train]
    t["matched"]=old[train]
    t["fold"]=fold[train]
    t.to_csv(O/"threshold_oof.csv")
    tests=areas(h,te,y)
    results=get_controls(h,te)
    p,d=results["V10"]
    ex=(~old[te])&good[te]
    thresholds=[]
    rng=np.random.default_rng(SEED)
    threshold={}
    for name,ids in [("all",train),("old",train[old[train]]),("extra",train[~old[train]])]:
        def estimate(z):
            return cutoff(y[z],forecast[z,2])
        cut=estimate(ids)
        samples=np.array([estimate(resample(rng,y,ids)) for _ in range(1000)])
        threshold[name]=cut
        thresholds.append(dict(population=name,n=len(ids),Ibc=sum(y[ids]==2),cut=cut,
            lower=np.quantile(samples,.025),upper=np.quantile(samples,.975),no_call_fraction=np.mean(samples>1)))
    u=pd.DataFrame(thresholds)
    u.to_csv(O/"threshold_estimates.csv",index=False)
    q=decisions(p,threshold["old"])
    q[ex]=decisions(p[ex],threshold["extra"])
    a,b=results["F0"]
    a,b=a.copy(),b.copy()
    a[ex]=p[ex]
    b[ex]=q[ex]
    rows=[]
    forecasts=[]
    for name,prob,e in [("V10_original",p,d),("V10_oof_global",p,decisions(p,threshold["all"])),
                         ("V10_oof_split",p,q),("F0_plus_oof_sparse",a,b)]:
        forecasts.append(frame(h,te,prob,e,np.where(ex,"extra",np.where(e>=0,"matched","abstain"))).assign(arm=name))
        for group in ["enrolled","matched","added"]:
            j=tests[group]
            rows.append(dict(arm=name,subset=group,**assess(y[te][j],prob[j],e[j])))
    pd.concat(forecasts).to_csv(O/"threshold_scores.csv.gz",compression={"method":"gzip","mtime":0})
    v=pd.DataFrame(rows)
    v.to_csv(O/"thresholds.csv",index=False)
    print(u.round(4).to_string(index=False))
    print(v[["arm","subset","TP","FP","AP","recall","FPR"]].round(4).to_string(index=False))

if __name__=="__main__":
    run()
