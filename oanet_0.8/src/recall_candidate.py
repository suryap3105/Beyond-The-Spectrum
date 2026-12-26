"""Check the proposed decisions against a second implementation and pin a new config."""
from recall_policy import (guard, digest, AMENDMENT, ORIGINAL, PROPOSED, OUT, write, save, run, pd, np, json,
    Path, POOL, before, registered, eligible)
from frozen_check import verify
from sklearn.metrics import confusion_matrix
from statsmodels.stats.proportion import proportion_confint
from metrics import prop
from scipy.special import expit,logit
import math

def compare():
    cfg=guard()
    verify()
    proof=json.loads((OUT/"dev_reproduction.json").read_text())
    if proof["different"]:raise ValueError("Prior replay differs")
    receipts=pd.read_csv(OUT/"dev_reproduction.csv")
    if not receipts.equal.all() or len(receipts)!=proof["outputs"]:raise ValueError("Prior replay incomplete")
    for name in ["results/calibration_predictions.csv","results/oof_villar.csv","data/processed/dev_features.parquet",ORIGINAL]:
        if digest(name)!=receipts.set_index("file").at[name,"replay"]:raise ValueError(name)
    d=pd.read_csv(OUT/"recall_development.csv",float_precision="round_trip").set_index("parent")
    cuts=pd.read_csv(OUT/"recall_thresholds.csv",float_precision="round_trip")
    counts=pd.read_csv(OUT/"recall_calls.csv")
    audit=[]
    for tag in ["final","baseline"]:
        q=pd.read_csv(OUT/("calibration_predictions.csv" if tag=="final" else "oof_villar.csv"),float_precision="round_trip").set_index("parent").sort_index()
        e=pd.read_parquet("data/processed/dev_features.parquet",columns=["last","peak_year"]).loc[q.index]
        if not q.index.equals(d.index) or not q.y.eq(d.y).all():raise ValueError("Unpaired")
        for yr in [2019,*POOL,2024]:
            base=q[(e.peak_year==yr-1)&(e["last"]<before(yr))&e.peak_year.ge(2020)]
            r=cuts[(cuts.arm==tag)&(cuts.year==yr)].iloc[0]
            if len(base)!=r.eligible or r.Ibc!=sum(base.y):raise ValueError("Different eligible population")
            # Independently enumerate every empirical threshold and test the recall constraint.
            vals=base.raw[base.y.eq(1)].to_numpy()
            valid=[x for x in base.raw.unique() if len(vals) and 2*(vals>=x).sum()>=len(vals)]
            v=max(valid,default=math.inf)
            if v!=r.raw_cut:raise ValueError("Nonmaximal threshold")
            if yr<2024:
                s=q[q.fold.eq(yr)]
                cal=(s.slope.iloc[0],s.intercept.iloc[0]) if tag=="final" and s.changed_map.iloc[0] else None
                desired=s.raw>=v
                if not desired.eq(d.loc[s.index,tag+"_new"]).all():raise ValueError("Mismatched call")
                for rule,got in (("old",s.mapped_call if tag=="final" else s.call),("new",desired)):
                    key=str(yr) if yr!=2019 else "2019_separate"
                    est=counts[counts.scope.eq(key)&counts.policy.eq(tag+"_"+rule)].iloc[0]
                    tn,fp,fn,tp=confusion_matrix(s.y,got,labels=[0,1]).ravel()
                    if (tn,fp,fn,tp)!=(est.TN,est.FP,est.FN,est.TP):raise ValueError("Confusion mismatch")
            else:cal=cfg[tag]["calibration"]
            prob=expit(cal[0]*logit(v)+cal[1]) if cal and math.isfinite(v) else v
            np.testing.assert_allclose(prob,r.proposed,rtol=1e-14,atol=0)
            audit.append(dict(arm=tag,year=yr,eligible=len(base),threshold_candidates=base.raw.nunique(),raw_cut=v,
                threshold_verified=True,decisions_verified="no test run" if yr==2024 else len(s)))
    for r in counts.itertuples():
        for key,n in (("precision",r.TP+r.FP),("recall",r.TP+r.FN)):
            if n:
                np.testing.assert_allclose(proportion_confint(r.TP,n,method="wilson"),[getattr(r,key+"_low"),getattr(r,key+"_high")],atol=1e-13,rtol=0)
    save(pd.DataFrame(audit),"recall_verification.csv")
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    n=receipt["Ibc"]
    save(pd.DataFrame([dict(hypothetical_detections=i,denominator=n,illustration_only=prop(i,n)) for i in range(n+1)]),"recall_resolution.csv")
    return cfg,cuts

def candidate():
    cfg,cuts=compare()
    if not eligible(pd.read_csv(OUT/"recall_differences.csv")):raise ValueError("No candidate")
    for arm in ("final","baseline"):
        r=cuts[cuts.year.eq(2024)&cuts.arm.eq(arm)].iloc[0]
        if not np.isfinite(r.proposed) or r.original!=cfg[arm]["cutoff"]:raise ValueError("Original cutoff mismatch")
        cfg[arm]["cutoff"]=float(r.proposed)
    for f in (ORIGINAL,AMENDMENT,"src/final_once.py","src/legacy_pipe.py","src/recall_policy.py","src/recall_candidate.py",
              "src/registry_audit.py","src/heldout_tables.py","results/recall_thresholds.csv","results/recall_differences.csv",
              "results/oof_villar.csv","results/calibration_predictions.csv"):
        registered(f)
        cfg["files"][f]=digest(f)
    cfg["policy_amendment"]="Half recall on the most recent eligible prior year, highest cutoff, include all ties. G7 approval separately required."
    cfg["primary_contrast"]="raw AP final minus baseline, paired 95% interval including zero is inconclusive"
    content=json.dumps(cfg,sort_keys=True,indent=2,allow_nan=False)
    if Path(PROPOSED).exists() and Path(PROPOSED).read_text().strip()!=content:raise ValueError("Candidate changed, preserve both versions")
    write(PROPOSED,content)
    write("preregistration/recall_candidate.sha256",digest(PROPOSED)+"  "+PROPOSED)
    print("Candidate",digest(PROPOSED),cfg["final"]["cutoff"],cfg["baseline"]["cutoff"])

if __name__=="__main__":
    with run(6,"6.7d-freeze",AMENDMENT):candidate()
