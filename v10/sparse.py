"""Post-audit, exploratory sparse route. Does not alter the locked V10 study."""
import numpy as np
import pandas as pd
import joblib
from cohort import summarize,usable
from v98_features import compute, seed
from astropy.cosmology import Planck13
from study import opened,get_controls,areas,deploy,I,O,F,frame
from models import SEED,candidate_fits,assess,curve,decisions,resample

def sparse_view(d,n=6):
    # Keep actual measurements on an evenly spaced subset of observing nights.
    t=np.floor(d[:,0])
    u=np.unique(t)
    if len(u)<=n:
        return d
    return d[np.isin(t,u[np.rint(np.linspace(0,len(u)-1,n)).astype(int)])]

def sparse_x(h,x,idx):
    visits=joblib.load(I/"visits.joblib")
    xa={k:a.copy() for k,a in x.items() if k in ("gr","z","host")}
    z=h.redshift.to_numpy(float)
    dm=np.full(len(z),np.nan)
    dm[z>0]=Planck13.distmod(z[z>0]).value
    for i in idx:
        d=sparse_view(visits[h.index[i]][0])
        if not usable(d):
            continue
        dust=h.MWEBV.iloc[i]
        xa["gr"][i]=summarize(d,dust)
        if z[i]>0:
            xa["z"][i,:-1]=compute(d,z[i],dust,dm[i],1,seed(d))[0]
    return xa

def go():
    h,x,y,roles,te=opened()
    tests=areas(h,te,y)
    sparse=tests["added"]
    c=get_controls(h,te)
    old=c["F0"]
    good=h.ok_gr.to_numpy()[te]
    train=np.sort(np.concatenate(roles))
    xa=sparse_x(h,x,train)
    use=(old[1]<0)&good
    rows,ps,diagnostics=[],[],[]
    models={}
    for tag,a in [("real",x),("six_nights",xa)]:
        blind=next(candidate_fits(a,y,roles,["gr"],strengths=[0.]))[0]
        for spec in ["gr","gr+z","gr+z+host"]:
            for m,stats in candidate_fits(a,y,roles,spec.split("+"),strengths=[0.,.5]):
                p,d,r=deploy(m,blind,x,te,good)
                name=tag+"_"+m.name
                models[name]=(m,blind)
                diagnostics.append(dict(arm=name,**stats,cut=m.cut))
                for base in ["F0","V10"]:
                    q,e=c[base][0].copy(),c[base][1].copy()
                    q[use],e[use]=p[use],d[use]
                    assert np.array_equal(e[~use],c[base][1][~use])
                    key=base+"+"+name
                    for group in ["added","enrolled","usable"]:
                        j=tests[group]
                        rows.append(dict(arm=key,subset=group,**assess(y[te][j],q[j],e[j])))
                    ps.append(frame(h,te,q,e,np.where(use,r,np.where(e>=0,base,"abstain"))).assign(arm=key))
    joblib.dump(models,O/"sparse_research.joblib",compress=3)
    t=pd.DataFrame(rows)
    t.to_csv(O/"sparse.csv",index=False)
    pd.concat(ps).to_csv(O/"sparse_scores.csv.gz",compression={"method":"gzip","mtime":0})
    sel=pd.DataFrame(diagnostics)
    sel.to_csv(O/"sparse_training.csv",index=False)
    print(sel.round(4).to_string(index=False))
    print(t.loc[t.subset.eq("added")&t.arm.str.startswith("F0"),["arm","TP","FP","AP","partial","low","loss"]].round(4).to_string(index=False))

if __name__=="__main__":
    go()
