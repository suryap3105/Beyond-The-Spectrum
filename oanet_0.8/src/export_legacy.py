"""Read-only bridge to the original Python 3.12 serialized H feature extractor."""
from common import *
sys.modules.pop("common")  # Historical graph_study has its own top-level common module.
import numpy as np,pandas as pd,joblib
from scipy.special import logit

def export():
    registered("preregistration/2026-12-20_drift.md")
    os.environ["NUMBA_CACHE_DIR"]=str(ROOT/".cache/numba")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(P/"v10_n8"))
    import inference
    from history5 import raw
    if "models" in sys.modules and Path(sys.modules["models"].__file__).parent==P/"v10_qml":
        del sys.modules["models"]
    sys.path.insert(0,str(P/"v101_102j"))
    from base_j import F,G,TH,MAIN,B as policy
    from v98_features import NAMES
    from fit_p import FIELDS
    names=list(NAMES)+[f"{b}_{k}" for b in "gr" for k in ["log_nights","max_snr","negative_frac","log_error"]]
    names+=["fit_"+k for k in FIELDS[:11]+FIELDS[13:28]]
    names+="pair_first pair_med pair_last pair_sigma pair_delta pair_slope pair_se pair_delta_se".split()
    names+="anchor_0 anchor_change15 anchor_change30 anchor_15 anchor_30".split()
    names += [f"day{d}_{f}" for d in (0,15,30) for f in ("sigma","weight","residual","se")]+["pair_count","pair_span"]
    assert len(names)==len(set(names))==121
    d,l=[pd.read_csv(ARCH/f"data/{name}_manifest.csv",index_col="oid",float_precision="round_trip") for name in ("development","chronological")]
    history,meta=raw()
    _,full,*_=joblib.load(P/"v10_n/results/observed.joblib")
    joint=pd.read_csv(P/"v101s/results/joint_parents.csv",index_col=0)
    views=joblib.load(P/"v101_102j/views.joblib")
    streams=joblib.load(P/"v101_102c/results/streams.joblib")
    x=pd.DataFrame(np.nan,index=d.index,columns=names,dtype="float32")
    for oid in d.index:
        v=views[oid]["H"]
        if policy.usable(v):
            x.loc[oid]=G.vec(v,streams[oid][1],joint.at[oid,"MWEBV"])[0]
    assert x.index.is_unique
    late=pd.DataFrame(np.nan,index=l.index,columns=names,dtype="float32")
    for o,r in l.iterrows():
        v=history[o]
        sel=TH.choose(np.c_[v,np.zeros(len(v))],np.full(len(v),30.),MAIN)[0]
        if policy.usable(v[sel]):
            late.loc[o]=G.vec(v[sel],np.empty((0,3)),r.ebv)[0]
    feats=pd.concat([x,late])
    base=pd.read_csv(ARCH/"predictions/scores.csv",index_col="oid")
    h=pd.read_csv(P/"v10_n5/results/historical_H.csv.gz").pivot(index="oid",columns="rotation",values="Ibc")
    diffs=[]
    for k in range(5):
        ids=d.index[d.fold==k].append(l.index)
        ok=feats.loc[ids].notna().any(axis=1)
        valid=ids[ok]
        X=feats.loc[valid].to_numpy(dtype="f4")
        pred,_=F.frozen(X,k)
        p=pd.Series(-12.,index=ids)
        p.loc[valid]=logit(pred(X)[:,2].clip(.0001,.9999))
        expected=base.loc[ids,"A"].copy()
        expected.loc[l.index]=logit(h.loc[l.index,k].clip(.0001,.9999)).fillna(-12)
        diff=(expected-p).abs()
        print(k,len(valid),diff.max(),(diff>1.e-6).sum(),flush=True)
        diffs.append(dict(rotation=k,objects=len(ids),max_abs=diff.max(),outside_tolerance=(diff>1e-6).sum()))
    save(pd.DataFrame(diffs),"H_replay_check.csv")
    assert not sum(z["outside_tolerance"] for z in diffs)
    feats.index.name="oid"
    feats.add_prefix("H_").to_csv("data/processed/H_inputs.csv.gz",float_format="%.17g",compression={"method":"gzip","mtime":0})
    rows=[]
    for panel,df,pool in [("development",d,full),("later",l,history)]:
        for oid,r in df.iterrows():
            v=pool[oid]
            rows.append(pd.DataFrame(v[:,:4],columns=["mjd","band","flux","sigma"]).assign(oid=oid,panel=panel))
    visits=pd.concat(rows,ignore_index=True)
    visits.to_csv("data/processed/old_visits.csv.gz",index=False,float_format="%.17g",compression={"method":"gzip","mtime":0})
    from importlib.metadata import distributions
    write("configs/legacy_environment.txt","\n".join(sorted(pkg.name+"=="+pkg.version for pkg in distributions())))
if __name__=="__main__":
    with run(2,"2.1-legacy-export"):
        export()
