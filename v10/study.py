"""Train and seal V10, score the opened audit, and bootstrap full V10 selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import joblib
from models import CL, SEED, choose, split, resample, assess, decisions, curve

ROOT = Path(__file__).resolve().parent
I, F, O = (ROOT/k for k in ["inputs","features","results"])
codes = dict(zip(CL,range(3)))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def state():
    h = pd.read_csv(F/"cohort.csv",index_col="object_id",float_precision="round_trip")
    with np.load(F/"physical.npz") as bank:
        assert np.array_equal(bank["ids"],h.index) and h.index.is_unique and h.parent.is_unique
        x = {k:bank[k] for k in bank.files if k!="ids"}
    tr = np.flatnonzero(h.eligible & h.ok_gr)
    te = np.flatnonzero(h["sample"].eq("future"))
    assert h.iloc[te].truth.isna().all() and not h.iloc[tr].overlaps_later.any()
    y = h.truth.map(codes).fillna(-1).to_numpy(int)
    roles = split(y,tr)
    assert np.array_equal(np.sort(np.concatenate(roles)),tr)
    return h,x,y,roles,te

def deploy(best,blind,x,ix,valid):
    p = np.full((len(ix),3),np.nan)
    d = np.full(len(ix),-1)
    r = np.full(len(ix),"abstain",dtype="U12")
    fallback = (~np.isfinite(x["z"][ix,-1])) & ("z" in best.head.fields)
    for m,model,name in [(valid & ~fallback,best,"selected"),(valid & fallback,blind,"redshiftless")]:
        if m.any():
            p[m] = model.predict(x,ix[m])
            d[m] = decisions(p[m],model.cut)
            r[m] = name
    return p,d,r

def frame(h,te,p,d,r):
    a = h.iloc[te][["parent"]].copy()
    a[CL] = p
    a["decision"] = np.array(CL+["abstain"])[d]
    a["route"] = r
    return a

def seal():
    h,x,y,roles,te = state()
    best,results = choose(x,y,roles)
    blind = results[0][0]
    O.mkdir(exist_ok=True)
    pd.concat([h.iloc[ix][["parent","truth","subtype","available_mjd","label_available_mjd"]].assign(role=key)
        for key,ix in zip(["fit","calibrate","threshold","select"],roles)]).to_csv(O/"roles.csv")
    table = pd.DataFrame([dict(name=m.name,cut=m.cut,temp=m.temp,selected=m is best,**r) for m,r in results])
    table.to_csv(O/"selection.csv",index=False)
    joblib.dump((best,blind),O/"v10.joblib",compress=3)
    p,d,r = deploy(best,blind,x,te,h.ok_gr.to_numpy()[te])
    a = frame(h,te,p,d,r)
    a.to_csv(O/"forecast.csv")
    files = [ROOT/v for v in ("study.py","models.py","cohort.py","inputs.json","requirements.txt",
             "features/cohort.csv","features/physical.npz","results/roles.csv","results/selection.csv",
             "results/v10.joblib","results/forecast.csv")]
    hashes = {v.relative_to(ROOT).as_posix():sha(v) for v in files}
    (O/"forecast_hashes.json").write_text(json.dumps(hashes,indent=2))
    print(table.round(4).to_string(index=False),flush=True)
    print("Selected and frozen",best.name, a.route.value_counts().to_dict(),flush=True)

def opened():
    hashes = json.loads((O/"forecast_hashes.json").read_text())
    for f,digest in hashes.items():
        if sha(ROOT/f)!=digest:
            raise ValueError("Mismatch before scoring: "+f)
    h,x,y,roles,te = state()
    t = pd.read_csv(I/"labels.csv",index_col="object_id").loc[h.index[te]]
    assert np.array_equal(t.parent,h.parent.iloc[te])
    assert sha(I/"labels.csv")==json.loads((ROOT/"inputs.json").read_text())["labels.csv"]["sha256"]
    y[te] = t.truth.map(codes).fillna(-1).to_numpy(int)
    h.loc[t.index,"subtype"] = t.type
    return h,x,y,roles,te

def get_controls(h,te):
    ref = pd.read_csv(ROOT/"benchmark"/"controls.csv.gz",float_precision="round_trip").query("fold==8")
    old = pd.read_csv(I/"future.csv.gz",float_precision="round_trip").set_index("object_id")
    later = pd.read_csv(O/"forecast.csv",float_precision="round_trip").set_index("object_id")
    sources = {"V9.9":old, **{k:v.set_index("object_id") for k,v in ref.groupby("arm")},"V10":later}
    out = {}
    for k,f in sources.items():
        a = f.loc[h.index[te]]
        assert np.array_equal(a.parent,h.parent.iloc[te])
        ok = a.S_m.to_numpy(bool) if "S_m" in a else (a.route!="abstain").to_numpy()
        p = a[CL].to_numpy(float)
        p[~ok] = np.nan
        d = a.decision.map(codes).fillna(-1).to_numpy(int)
        d[~ok] = -1
        out[k] = (p,d)
    return out

def areas(h,te,y):
    t = h.iloc[te]
    valid = y[te]>=0
    old = (t.Q_D & t.redshift.gt(0)).to_numpy()
    good = t.ok_gr.to_numpy()
    return dict(enrolled=valid,matched=valid&old,added=valid&good&~old,
        usable=valid&good,dense=valid&good&t.dense.to_numpy(),host=valid&good&t.has_host.to_numpy(),
        binary=valid&good&(y[te]!=0),missing_z=valid&~t.redshift.gt(0).to_numpy())

def score():
    h,x,y,roles,te = opened()
    tests = areas(h,te,y)
    ctrls = get_controls(h,te)
    metrics, conf, bins = [],[],[]
    for name,(p,d) in ctrls.items():
        for key,m in tests.items():
            metrics.append(dict(arm=name,subset=key,**assess(y[te][m],p[m],d[m])))
        for sub in sorted(h.subtype.iloc[te].dropna().unique()):
            m = h.subtype.iloc[te].eq(sub).to_numpy()
            conf.append(dict(arm=name,subtype=sub,n=sum(m),**dict(zip(CL+["abstain"],np.bincount(
                np.where(d[m]<0,3,d[m]),minlength=4)))))
        z = tests["enrolled"]&(d>=0)
        for k in range(10):
            m = z & (np.minimum(9,np.floor(10*p[:,2]))==k)
            if m.any():
                bins.append(dict(arm=name,bin=k,n=sum(m),predicted=p[m,2].mean(),observed=(y[te][m]==2).mean()))
    tab = pd.DataFrame(metrics)
    tab.to_csv(O/"metrics.csv",index=False)
    pd.DataFrame(conf).to_csv(O/"subtypes.csv",index=False)
    pd.DataFrame(bins).to_csv(O/"reliability.csv",index=False)
    print(tab[tab.subset.isin(["matched","enrolled","added"])].round(4).to_string(index=False),flush=True)

def init():
    global X,Y,R,T,A,V,P,D
    h,X,Y,R,T = opened()
    A = areas(h,T,Y)
    V = h.ok_gr.to_numpy()[T]
    P,D = get_controls(h,T)["F0"]

def replicate(i):
    rng = np.random.default_rng(SEED+i+11)
    roles = tuple(resample(rng,Y,j) for j in R)
    best,table = choose(X,Y,roles,SEED+i)
    blind = table[0][0]
    p,d,_ = deploy(best,blind,X,T,V)
    b,e,_ = deploy(blind,blind,X,T,V)
    row = dict(draw=i,winner=best.name,cut=best.cut,temp=best.temp)
    for subset in ("matched","enrolled"):
        j = resample(rng,Y[T],np.flatnonzero(A[subset]))
        met = assess(Y[T[j]],p[j],d[j])
        for key,v in met.items():
            row[subset+"_"+key] = v
        for ctl,q,t in [("blind",b,e),("F0",P,D)]:
            if ctl=="F0" and subset!="matched":
                continue
            base = assess(Y[T[j]],q[j],t[j])
            for key in ("AP","partial","low","loss","recall","FPR"):
                row[subset+"_delta_"+ctl+"_"+key] = met[key]-base[key]
    return row

def bootstrap(draws,workers):
    cache = O/"retraining"
    cache.mkdir(exist_ok=True)
    tag = sha(O/"forecast_hashes.json")[:16]+sha(ROOT/"benchmark"/"controls.csv.gz")[:12]
    path = lambda i: cache/f"{tag}_{i//20:04d}.csv"
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        chunks = []
        for i in range(0,draws,20):
            end = min(i+20,draws)
            if path(i).exists() and len(pd.read_csv(path(i)))==end-i:
                chunk = pd.read_csv(path(i))
            else:
                chunk = pd.DataFrame(pool.map(replicate,range(i,end)))
                chunk.to_csv(path(i),index=False)
            chunks.append(chunk)
            print("Full selection bootstrap",end,flush=True)
    allrows = pd.concat(chunks)
    assert allrows.draw.tolist()==list(range(draws))
    allrows.to_csv(O/"bootstrap.csv",index=False)
    allrows.select_dtypes(include="number").quantile([.025,.5,.975]).T.to_csv(O/"intervals.csv")
    print(allrows.winner.value_counts().to_dict())

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws",type=int,default=500)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--resume",action="store_true")
    args = ap.parse_args()
    if not args.resume:
        seal()
    score()
    if args.draws:
        bootstrap(args.draws,args.workers)
