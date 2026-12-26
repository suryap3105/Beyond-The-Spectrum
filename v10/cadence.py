"""Hold both checkpoint families fixed. Delete alternate nights and refit posterior draws."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from benchmark import Data,infer
from predict import sp,posterior_record,draws,prepare_priors
from cohort import thin,usable,summarize
from study import ROOT,I,O,opened,get_controls,areas,frame,deploy,sha,CL
from models import assess
from ablate import compare,PAIRS

def fit(job):
    oid,d,z,ebv=job
    sp.PRIORS=ROOT/"ztf.yaml"
    d=thin(d)
    q=True
    for band in (0,1):
        a=d[d[:,1]==band]
        f,e=np.abs(a[:,2]),a[:,3]
        if sum(f/e>3)<5 or np.std(f)<e.mean() or np.ptp(f)<3*e.mean():
            q=False
    fit=sp.fit_curve(oid,d,ebv) if q and z>0 else None
    post,meta=posterior_record(fit)
    return q,usable(d),draws(d,z,ebv),post,meta

def run():
    prepare_priors()
    h,x,y,roles,te=opened()
    tests=areas(h,te,y)
    c=get_controls(h,te)
    # Use every paired usable object. No thinned curve borrows full-cadence fits.
    mask=tests["usable"] & h.ok_thin.to_numpy()[te]
    j=te[mask]
    hh=h.iloc[j].copy()
    visits=joblib.load(I/"visits.joblib")
    jobs=[(oid,visits[oid][0],r.redshift,r.MWEBV) for oid,r in hh.iterrows()]
    cache=O/"cadence_cache"
    cache.mkdir(exist_ok=True)
    tag=sha(ROOT/"cadence.py")[:12]+sha(I/"visits.joblib")[:12]
    results=[]
    with ProcessPoolExecutor(6) as pool:
        for n in range(0,len(jobs),100):
            path=cache/(tag+f"_{n:04d}.joblib")
            if not path.exists():
                group=list(pool.map(fit,jobs[n:n+100]))
                joblib.dump(group,path,compress=2)
            results.extend(joblib.load(path))
            print("Alternate-night replay",len(results),flush=True)
    q,v,phys,post,meta=map(np.array,zip(*results))
    assert v.all()
    hh["Q_D"]=q
    D=Data(hh,{"A":phys},post,meta)
    cp=joblib.load(ROOT/"benchmark"/"F0.joblib")
    ix=np.arange(len(j))
    p,d,r=infer(cp["model"],D,ix,cp["cal"],cp["threshold"])
    p[d<0]=np.nan
    xx=dict(gr=x["thin"][j],host=x["host"][j],z=np.column_stack((phys[:,0],hh.redshift)),
           post=np.median(np.delete(post,3,axis=2),axis=1))
    xx["z"][~hh.redshift.gt(0).to_numpy()]=np.nan
    v10=deploy(*joblib.load(O/"v10.joblib"),xx,ix,v)
    rows=[]
    fs=[]
    for name,(a,b,rt) in {"F0":(p,d,r),"V10":v10}.items():
        full,fd=c[name][0][mask],c[name][1][mask]
        fs.append(frame(h,j,a,b,rt).assign(arm=name))
        for group in ["usable","matched","added","dense"]:
            test=tests[group][mask]
            support=test & (fd>=0)&(b>=0)
            if not support.any():
                continue
            for view,probs,decl in [("all",full,fd),("alternate",a,b)]:
                rows.append(dict(arm=name,subset=group,view=view,
                       coverage_n=int(test.sum()),covered=int(sum(test&(decl>=0))),
                       **assess(y[j][support],probs[support],decl[support])))
            compare(name+"_all_minus_alternate",group,y[j][support],a[support],full[support])
    pd.concat(fs).to_csv(O/"alternate.csv.gz",compression={"method":"gzip","mtime":0})
    pd.DataFrame(rows).to_csv(O/"cadence_full.csv",index=False)
    t=pd.DataFrame(PAIRS)
    t.to_csv(O/"cadence_intervals.csv",index=False)
    print(t[t.metric=="AP"].round(4).to_string(index=False))

if __name__=="__main__":
    run()
