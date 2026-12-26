"""Generate challenge forecasts without loading audit labels. No post-hoc selection."""
from base import *
from probes import train,transport,folds,matrix
from concurrent.futures import ProcessPoolExecutor

def jobs():
    h,x,y,te=dataset()
    proxy=te[h.year.iloc[te].eq(2025).to_numpy()&h.ok_gr.to_numpy()[te]]
    w={}
    for key in ["original","dated"]:
        w[key]=transport(h,np.flatnonzero(h[key]),proxy,key)
    np.savez(R/"transport.npz",**w)
    config=json.loads((HERE/"design.json").read_text())
    records=[]
    for kind in config["learners"]:
        for arm in config["arms"]:
            records.append((kind,arm,"population","gr+z"))
        for feature in ["thin","gr_matched","gr","gr+lum","gr+z+host","gr+z+post","gr+z+host+post","union","gr+host"]:
            records.append((kind,"dated","information",feature))
    return records

def setup():
    global H,X,Y,TE,W,FOLD
    H,X,Y,TE=dataset()
    X["lum"]=X["z"][:,[NAMES.index(b+"_absolute_peak") for b in "gr"]]
    W=dict(np.load(R/"transport.npz"))
    flavor=np.select([H.original,H.new_dated],[0,1],default=2)
    FOLD=folds(Y,np.flatnonzero(H.archival),H.prior_support.to_numpy(),flavor)

def generate(job):
    kind,arm,group,features=job
    ref=np.flatnonzero(H.original)
    idx=ref
    if arm=="positive_only":
        idx=np.flatnonzero(H.original|(H.new_dated & H.truth.eq("Ibc")))
    elif arm=="undated_sensitivity":
        idx=np.flatnonzero(H.archival)
    elif arm.startswith("dated"):
        idx=np.flatnonzero(H.dated)
    weights=W["original"] if arm=="transport" else (W["dated"] if arm=="dated_transport" else None)
    if features in ("thin","gr_matched"):
        ref=ref[H.ok_thin.to_numpy()[ref]]
        idx=idx[H.ok_thin.to_numpy()[idx]]
    a=matrix(X,"gr" if features=="gr_matched" else features)
    m,t,cut,oof=train(a,Y,idx,ref,FOLD,kind,importance=weights,natural=arm=="dated_natural")
    key=kind+"__"+arm+"__"+features
    support=H.ok_gr.to_numpy()[TE].copy()
    if features in ("thin","gr_matched"):support&=H.ok_thin.to_numpy()[TE]
    if features=="union":support&=H.ok_union.to_numpy()[TE]
    p=np.full((len(TE),3),np.nan)
    p[support]=calibrated(m.predict_proba(a[TE[support]]),t)
    d=decisions(p,cut)
    if group=="population":
        joblib.dump(dict(estimator=m,temp=t,cut=cut,fields=features),R/"models"/(key+".joblib"),compress=3)
    pred=pd.DataFrame(p,columns=CL)
    pred=pred.assign(object_id=H.index[TE],key=key,decision=d)
    hist=pd.DataFrame(oof,columns=CL).assign(object_id=H.index[idx],key=key,fold=FOLD[idx])
    info=dict(key=key,kind=kind,arm=arm,features=features,group=group,train=len(idx),
        positive=int(sum(Y[idx]==2)),extra_positive=int(sum((Y[idx]==2)&~H.prior_support.to_numpy()[idx])),temperature=t,cut=cut)
    return pred,hist,info

def run():
    verify_base()
    (R/"models").mkdir(exist_ok=True)
    grid=jobs()
    predictions,historical,manifest=[],[],[]
    with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
        for p,o,m in pool.map(generate,grid):
            predictions.append(p)
            historical.append(o)
            manifest.append(m)
            print(m["key"],flush=True)
    for rows,name in [(predictions,"forecast"),(historical,"oof")]:
        frame=pd.concat(rows)
        assert not frame.duplicated(["object_id","key"]).any()
        frame.to_csv(R/(name+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(manifest).to_csv(R/"fit.csv",index=False)
    paths=[HERE/k for k in ["study101.py","base.py","probes.py","build.py","design.json","reports.csv"]]
    paths+=[R/k for k in ["parents.csv","measurements.npz","fit.csv","forecast.csv.gz","oof.csv.gz","transport.npz"]]
    paths+=list((R/"models").glob("*.joblib"))
    (R/"seal.json").write_text(json.dumps({k.relative_to(HERE).as_posix():sha(k) for k in paths},indent=2))
    print("Sealed",len(grid),"arms")
if __name__=="__main__":run()
