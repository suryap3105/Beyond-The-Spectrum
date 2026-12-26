"""Reproduce frozen forecasts and attribute every later Ibc false positive/negative."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from v99_protocol import ROOT,V98,CACHE98,CL,SEED,csv,save_json,freeze,sha

def reproduce():
    from v98_fit import ARMS
    from v98_score import check_lock,metrics
    freeze();check_lock()
    public=pd.read_csv(V98/"independent_evaluation/labels.csv").set_index("object_id")
    baseline=pd.read_csv(V98/"independent_evaluation/metrics.csv")
    atlas=[]
    for model in ("selected","SP_R8"):
        for sample,folds in (("development",range(10)),("future",[-1])):
            pref="selected_full_{}" if model=="selected" else "three_full_{}_SP_R8"
            t=pd.concat([pd.read_csv(V98/"sealed_forecasts"/(pref.format(f)+".csv.gz")) for f in folds])
            if sample=="future":
                t["truth"]=t.object_id.map(public.truth);t["subtype"]=t.object_id.map(public.type)
            t=t[t.eligible&t.redshift.gt(0)&t.truth.isin(CL)].copy()
            m=metrics(t,CL,t.decision)
            old=baseline.query("sample==@sample and model==@model and task=='three' and view=='full' and cohort=='qualified'").iloc[0]
            for k in ["TP","FP","AP","recall_at_02_FPR","macro_F1","log_loss","balanced_loss"]:
                if not np.isclose(old[k],m[k],atol=1e-12):raise ValueError((sample,model,k,old[k],m[k]))
            atlas.append(dict(sample=sample,model=model,**m))
    csv(pd.DataFrame(atlas),"reproduction/v98_metrics.csv")
    from verify_ztf_v97 import verify_history
    save_json("reproduction/protected_history.json",verify_history())

def audit():
    t=pd.read_csv(V98/"independent_evaluation/case_forecasts.csv.gz")
    future=t[t["sample"]=="future"].set_index("object_id").copy()
    diag=future[(future.truth=="Ibc")^(future.decision=="Ibc")].copy()
    if len(diag)!=73:raise ValueError("Frozen mistake count changed")
    cov=pd.read_csv(V98/"acquisition/coverage.csv.gz").set_index("object_id")
    diag=diag.join(cov[["A","B","C","A_pre_nights","A_tail_nights","C_pre_nights","C_tail_nights","negative","weak"]])
    from v98_features import NAMES
    with np.load(CACHE98/"bank/A_full.npz") as z:
        v=z["features"][pd.Index(z["ids"]).get_indexer(diag.index)]
    for name in ("r_FWHM","g_FWHM","r_rise_lower_bound","r_fall_lower_bound","r_late_slope","colour_slope_0_15","r_pre_peak_span","r_post_peak_span"):
        a=v[:,:,NAMES.index(name)]
        diag[name+"_supported_draws"]=np.isfinite(a).sum(axis=1)
        diag[name]=pd.DataFrame(a).median(axis=1).values
    branches=[("full",s) for s in ["SP_R8","expanded","C_union","union_draws","revised_and_legacy","SP_R5_R6"]]+[("unknown_z","SP_R8"),("unknown_z","ranking")]
    calls=[future.decision.eq("Ibc")]
    for regime,s in branches:
        x=pd.read_csv(V98/"sealed_forecasts"/f"three_{regime}_-1_{s}.csv.gz").set_index("object_id").loc[future.index]
        diag[regime+"_"+s]=x.decision;diag[regime+"_"+s+"_pIbc"]=x.Ibc
        calls.append(x.decision.eq("Ibc"))
    diag["direction"]=diag.truth+" to "+diag.decision
    csv(diag.reset_index(),"audit/73_ibc_errors.csv")
    sums=[]
    for sample,g in t.groupby("sample"):
        y=g.truth.eq("Ibc");w=np.where(y,.083/y.mean(),.917/(1-y.mean()))
        sums.append(dict(sample=sample,AP=average_precision_score(y,g.Ibc),AP_083=average_precision_score(y,g.Ibc,sample_weight=w),
                         equal_prior_AP=average_precision_score(y,g.Ibc_evidence_score)))
    csv(pd.DataFrame(sums),"audit/prevalence.csv")
    tab=pd.concat(calls,axis=1)
    csv(pd.DataFrame([dict(pool=title,TP=(c&future.truth.eq("Ibc")).sum(),FP=(c&future.truth.ne("Ibc")).sum()) for title,c in
        [("three-model diagnostic union",tab.iloc[:,[1,2,7]].any(axis=1)),("nine-model diagnostic union",tab.any(axis=1))]]),"audit/complementarity.csv")
    a,b=[pd.read_csv(V98/"calibration"/f"three_full_-1_{s}.csv.gz").set_index("object_id").sort_index() for s in ("legacy_matched","SP_R8")]
    assert a.index.equals(b.index)
    y=a.truth.eq("Ibc").values;rng=np.random.default_rng(SEED)
    d=[]
    for _ in range(2000):
        ix=np.concatenate([rng.choice(c,len(c)) for c in (np.flatnonzero(y),np.flatnonzero(~y))])
        d.append(average_precision_score(y[ix],a.Ibc.values[ix])-average_precision_score(y[ix],b.Ibc.values[ix]))
    save_json("audit/calibration_bootstrap.json",dict(n=len(y),ibc=int(y.sum()),difference=average_precision_score(y,a.Ibc)-average_precision_score(y,b.Ibc),lo=np.quantile(d,.025),hi=np.quantile(d,.975),win_fraction=float(np.mean(np.asarray(d)>0))))
if __name__=="__main__":reproduce();audit()
