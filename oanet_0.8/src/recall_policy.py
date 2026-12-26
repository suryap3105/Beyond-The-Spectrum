"""Operating decisions only. No model training, prediction calls or access to later rows."""
from approved import approved, registered, run, json, OUT, Path, REP, SEED, save, write, hashlib
from phase4 import development
from protocol import before, weights, summarize, calls, check, cutoff
from metrics import wilson, prop, fmt
from learning import transform
from g4_amendment import POOL, pool_predictions
import numpy as np
import pandas as pd

AMENDMENT="preregistration/2026-12-20_recall_after_G7_NO_GO.md"
ORIGINAL="configs/final_model.json"
PROPOSED="configs/recall_candidate.json"
OLD_SHA="bf305b693e71081c9c9fe3f45eab860c64a850980c05ec3e62d40f5ce25fa903"
AMEND_SHA="e5c3f3d3332f04ad5b2bae5583786c4d7e7138510353dfadeaec69327a8145fe"
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def guard():
    approved()
    for name,sha in ((AMENDMENT,AMEND_SHA),(ORIGINAL,OLD_SHA)):
        registered(name)
        if digest(name)!=sha:raise ValueError("Changed "+name)
    return json.loads(Path(ORIGINAL).read_text())

def half(y,s):
    if not len(y):return np.inf
    y,s=check(y,s)
    positives=np.sort(s[y==1])[::-1]
    if not 0<len(positives)<len(y):return np.inf
    return float(positives[(len(positives)-1)//2])

def mapped(cut,cal):
    return float(transform(cut,cal)) if np.isfinite(cut) else np.inf

def prior_for(d,year):
    past=d[d.fold.isin(POOL)&d.fold.lt(year)&d["last"].lt(before(year))]
    return past[past.fold.eq(past.fold.max())]

def parents():
    q=development()
    cols=["oid","family","type","source","peak_year","registry_screen","model_screen","near_record","tns_match","unmatched_exact","strict_exact"]
    if q[cols].isna().any().any() or (q.groupby("parent")[cols].nunique()!=1).any().any():raise ValueError("Inconsistent development metadata")
    t=q.drop_duplicates("parent").set_index("parent",verify_integrity=True)[cols].sort_index()
    t["last"]=q.groupby("parent").mjd.max()
    t["fold"]=t.peak_year
    t["y"]=t.family.eq("Ibc").astype(int)
    if not t.tns_match.all() or not t.type.isin(["SN Ib","SN Ic","SN Ic-BL","SN Ib/c"]).eq(t.y).all():raise ValueError("Endpoint")
    if not t.unmatched_exact.eq(~t.model_screen&~t.near_record).all() or not t.strict_exact.eq(t.unmatched_exact&~t.registry_screen).all():
        raise ValueError("Screen")
    return t

def prior_sensitivity(past,cal):
    variants=[]
    for i in past.index[past.y.eq(1)]:
        subset=past.drop(i)
        variants.append((i,mapped(half(subset.y,subset.raw),cal)))
    return variants

def decide(t,config,tag):
    spec=config[tag]
    augmented=tag=="final"
    path="calibration_predictions.csv" if augmented else "oof_villar.csv"
    z=pd.read_csv(OUT/path,float_precision="round_trip")
    pool_predictions(z)
    z=z.set_index("parent",verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(z[["oid","family","type","source","fold","y"]],t.loc[t.fold.ge(2019),["oid","family","type","source","fold","y"]],check_dtype=False)
    z["last"]=t.loc[z.index,"last"]
    z["prob"]=z.platt if augmented else z.raw
    z["old"]=z.mapped_call if augmented else z.call
    z["new"]=False
    rows=[]; leave=[]
    for year in (2019,*POOL,2024):
        prev=prior_for(z,year)
        if len(prev) and (prev.fold.max()>=year or prev["last"].max()>=before(year)):raise ValueError("Time leakage")
        deploy=year==2024
        # No reference to future parent records. This iteration only constructs the proposed cutoff.
        cur=None if deploy else z.loc[z.fold.eq(year)]
        if deploy:
            cal=spec["calibration"]
            prior_n=spec["prior_N"]
            old=spec["cutoff"] if not spec["abstain_all"] else np.inf
        else:
            if cur.empty or not cur.index.intersection(prev.index).empty:raise ValueError("Overlap")
            cal=cur[["slope","intercept"]].iloc[0].tolist() if augmented and cur.changed_map.all() else None
            prior_n=int(cur.prior_N.iloc[0]) if augmented else len(prev)
            old=float(cur["mapped_cut" if augmented else "cut"].iloc[0])
            np.testing.assert_allclose(transform(cur.raw,cal),cur.prob,rtol=1e-12,atol=1e-13)
            if not (cur.prob>=old).eq(cur.old).all():raise AssertionError("Original decisions changed")
        if prior_n!=len(prev):raise ValueError("Unexpected prior coverage")
        old_raw=cutoff(prev.y,prev.raw) if len(prev) else np.inf
        np.testing.assert_allclose(mapped(old_raw,cal),old,rtol=1e-12,atol=1e-13)
        raw=half(prev.y,prev.raw)
        cut=mapped(raw,cal)
        if not deploy:
            z.loc[cur.index,"new"]=cur.prob.ge(cut)
        for i,v in prior_sensitivity(prev,cal):
            row=dict(arm=tag,year=year,removed=i,cut=v)
            if not deploy:
                mask=cur.prob.ge(v)
                row.update(calls=int(mask.sum()),TP=int(cur.y[mask].sum()))
            leave.append(row)
        rows.append(dict(arm=tag,year=year,prior_year=int(prev.fold.max()) if len(prev) else None,
            eligible=len(prev),Ibc=int(prev.y.sum()),last_mjd=prev["last"].max(),exclusive_boundary=before(year),
            original=old,raw_cut=raw,proposed=cut,prior_hits=int((prev.raw.ge(raw)&prev.y.eq(1)).sum()),
            prior_calls=int(prev.raw.ge(raw).sum()),ties=int(prev.raw.eq(raw).sum())))
    return z[["raw","prob","old","new"]].add_prefix(tag+"_"),rows,leave

def metrics(d,name):
    rows=[]
    for tag in ("final_old","final_new","baseline_old","baseline_new"):
        y=d.y.to_numpy(int); a=d[tag].to_numpy(int)
        c=calls(y,a)
        tp,fp,fn,tn=[c[key] for key in ("TP","FP","FN","TN")]
        rows.append(dict(scope=name,policy=tag,N=len(d),Ibc=int(y.sum()),calls=int(a.sum()),**c,
            sensitivity=prop(tp,tp+fn),purity=prop(tp,tp+fp),workload=prop(tp+fp,len(d)),FPR=prop(fp,fp+tn)))
    return rows

def contrasts(y,d,w):
    total=w.sum(axis=1); pos=w@y
    with np.errstate(divide="ignore",invalid="ignore"):
        stats={}
        for tag in ("final_old","final_new","baseline_new"):
            a=d[tag].to_numpy(int)
            tp=w@(a*y); calls=w@a
            stats[tag]={"recall":tp/pos,"precision":tp/calls,"workload":calls/total}
        v=stats["final_new"]
        out={"precision_minus_prevalence":v["precision"]-pos/total}
        for ref in ["final_old","baseline_new"]:
            for k in v:out[k+"_minus_"+ref]=v[k]-stats[ref][k]
    return out

def paired(d,scope):
    d=d.sort_index()
    if not d.index.is_unique:raise ValueError("Repeated parent")
    y=d.y.to_numpy(int)
    store={}
    for w in weights(len(y)):
        for k,x in contrasts(y,d,w).items():store.setdefault(k,[]).append(x)
    # One parent deleted at a time, predictions and decisions held fixed.
    omitted={}
    for i in range(0,len(y),64):
        ix=np.arange(i,min(i+64,len(y)))
        w=np.ones((len(ix),len(y)),int)
        w[np.arange(len(ix)),ix]=0
        for k,x in contrasts(y,d,w).items():omitted.setdefault(k,[]).append(x)
    out=[]
    for k,x in store.items():
        est=summarize(np.concatenate(x))
        v=np.concatenate(omitted[k])
        v=v[np.isfinite(v)]
        out.append(dict(scope=scope,contrast=k,**est,summary=fmt(est["value"],[est["low"],est["high"]]) if est["supported"] else "undefined or insufficient",
            deletion_min=v.min() if len(v) else None,deletion_max=v.max() if len(v) else None,valid_deletions=len(v)))
    return out

def eligible(diff):
    h=diff[diff.scope.eq("primary")].set_index("contrast")
    return all(h.at[k,"supported"] and h.at[k,"low"]>0 for k in ("recall_minus_final_old","precision_minus_prevalence"))

def build():
    config=guard()
    t=parents()
    d=t[t.fold.ge(2019)].copy()
    rows=[];leave=[]
    for tag in ("final","baseline"):
        s,record,variants=decide(t,config,tag)
        d=d.join(s,validate="one_to_one")
        rows.extend(record); leave.extend(variants)
    d.insert(0,"parent",d.index)
    p,first=pool_predictions(d.reset_index(drop=True))
    p=p.set_index("parent",verify_integrity=True)
    if not p.index.is_unique or len(first)!=322 or (len(p),p.y.sum())!=(4285,206):raise ValueError("Incorrect population")
    if p.loc[p.fold.eq(2020),["final_new","baseline_new"]].any().any():raise ValueError("No history")
    counts=[]; diffs=[]
    for name,subset in [("primary",p),("prior_available",p[p.fold.gt(2020)]),("2019_separate",first),*((str(k),v) for k,v in p.groupby("fold"))]:
        counts.extend(metrics(subset,name))
        if name in ("primary","prior_available"):diffs.extend(paired(subset,name))
    scores=pd.DataFrame(counts)
    changes=pd.DataFrame(diffs)
    save(scores,"recall_calls.csv")
    save(changes,"recall_differences.csv")
    save(pd.DataFrame(leave),"recall_threshold_deletions.csv")
    # Full precision needed to distinguish adjacent cutoffs at deployment.
    pd.DataFrame(rows).to_csv(OUT/"recall_thresholds.csv",index=False,float_format="%.17g",lineterminator="\n")
    d.to_csv(OUT/"recall_development.csv",index=False,float_format="%.17g",lineterminator="\n")
    print(scores[["scope","policy","sensitivity","purity","calls","FP"]].to_string(index=False))
    print(changes[["scope","contrast","summary","valid","deletion_min","deletion_max"]].to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print("Eligible for author consideration",eligible(changes))

if __name__=="__main__":
    with run(6,"6.7b",AMENDMENT):build()
