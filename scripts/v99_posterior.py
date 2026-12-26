"""New detection-only Superphot+ refits and historical Monte Carlo stability checks."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import joblib
import numpy as np
import pandas as pd
from v98_posterior import fit_curve
from v99_protocol import ROOT,CACHE,CACHE98,csv

def path_for(oid):
    p=CACHE98/"posteriors"/(oid+".npz")
    return p if p.exists() else CACHE/"posteriors"/(oid+".npz")

def fit_one(job):
    oid,curve,ebv,rep=job
    dest=(CACHE/("repeats" if rep else "posteriors")/(oid+".npz"));dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        result=fit_curve(oid+("-independent99" if rep else ""),curve,ebv)
        if result is None:return
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb") as f:np.savez_compressed(f,**result)
        tmp.replace(dest)

def run():
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    curves=joblib.load(CACHE/"visits.joblib")
    jobs=[(i,curves[i][0],r.MWEBV,False) for i,r in h[h.Q_D].iterrows() if not path_for(i).exists()]
    history=h[h.Q_D&h["sample"].eq("development")&h.truth.isin(["Ia","II","Ibc"])]
    # Stratified independent sampler runs are kept separate from the training posterior.
    ordered=sorted(history.index,key=lambda s:hashlib.sha256(s.encode()).digest())
    ids=history.loc[ordered].groupby("truth").head(5).index
    jobs += [(i,curves[i][0],h.at[i,"MWEBV"],True) for i in ids]
    with ProcessPoolExecutor(3) as pool:list(pool.map(fit_one,jobs))
    report=[]
    for i in ids:
        a=np.load(path_for(i));b=np.load(CACHE/"repeats"/(i+".npz"))
        scale=np.maximum(np.quantile(a["draws"],.84,axis=0)-np.quantile(a["draws"],.16,axis=0),1e-6)
        for n in [8,16,32,64,128]:
            center=np.median(a["draws"][:n],axis=0)
            report.append(dict(object_id=i,truth=h.at[i,"truth"],draws=n,median_scaled_error=np.median(abs(center-np.median(b["draws"],axis=0))/scale),
                               logz_delta=float(a["logz"]-b["logz"]),quality_agreement=bool((a["median_chisq"]<=1.2)==(b["median_chisq"]<=1.2))))
    csv(pd.DataFrame(report),"posterior/independent_runs.csv")
    print("New or missing fits attempted",len(jobs)-len(ids),"repeat samplers",len(ids),flush=True)
if __name__=="__main__":run()
