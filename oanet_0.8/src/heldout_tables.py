"""Render only from the run's cached predictions, never from original input rows."""
from approved import *
from protocol import paired,calls,reliability,weights,summarize
from metrics import prop,fmt
from evaluation import omission,reliability_plot
import numpy as np,pandas as pd

def binary_metrics(y,call,w):
    tp=w@(y*call)
    with np.errstate(divide="ignore",invalid="ignore"):
        return {"precision":tp/(w@call),"recall":tp/(w@y)}

def comparison(z,arms,reference,label):
    z=z.sort_values("parent")
    assert z.parent.is_unique and len(z)
    scores=z[["parent","y",*arms]]
    m=paired(scores,reference)
    all_draws={arm:{"Brier":[],"recall":[],"precision":[]} for arm in arms}
    d=[]
    for arm in arms:
        y=z.y.to_numpy(int)
        a=z[arm+"_call"].to_numpy(int)
        p=z[arm+"_prob"].to_numpy()
        assert np.isfinite(p).all()
        o=calls(y,a)
        d.append(dict(arm=arm,group=label,**o,call_precision=prop(o["TP"],o["TP"]+o["FP"]),call_recall=prop(o["TP"],o["TP"]+o["FN"])))
        for w in weights(len(z)):
            v=binary_metrics(y,a,w)
            v["Brier"]=(w@((p-y)**2))/w.sum(axis=1)
            for k,values in v.items():all_draws[arm][k].append(values)
    rows=[]
    for arm,vec in all_draws.items():
        for key,datasets in vec.items():
            x=np.concatenate(datasets)
            if key=="Brier":rows.append(dict(arm=arm,metric=key,comparison="estimate",**summarize(x)))
            if arm==reference:continue
            delta=x-np.concatenate(all_draws[reference][key])
            rows.append(dict(arm=arm,metric=key,comparison="minus_"+reference,**summarize(delta)))
    # AP/ROC/curve points use raw rankings. Calibration uses chosen probabilities.
    m=pd.concat([m[m.metric!="Brier"],pd.DataFrame(rows)],ignore_index=True)
    m["summary"]=[fmt(t.value,[t.low,t.high]) if t.supported else "undefined or insufficient draws" for t in m.itertuples()]
    m["group"]=label
    m["N"]=len(z)
    m["positive"]=z.y.sum()
    m["reference"]=reference
    return m,pd.DataFrame(d)

def tables(z):
    common=z[z.supported]
    cases=[("primary",z,["baseline","final"],"baseline"),
       ("supported",common,["H","B","baseline","final"],"B"),
       ("strict",z[z.strict_exact],["baseline","final"],"baseline")]
    metrics=[];decisions=[];bins=[];checks=[]
    for label,x,arms,ref in cases:
        if not len(x):continue
        x=x.sort_values("parent")
        m,d=comparison(x,arms,ref,label)
        metrics.append(m);decisions.append(d)
        for arm in arms:bins.append(reliability(x.y,x[arm+"_prob"]).assign(arm=arm,group=label))
        if min((x.y==0).sum(),(x.y==1).sum())>=2:
            a=omission(x.y,x.final)
            change=a-omission(x.y,x[ref])
            checks.append(dict(group=label,ref=ref,min_AP=a.min(),max_AP=a.max(),min_delta=change.min(),max_delta=change.max(),
                low_parent=x.parent.iloc[change.argmin()],high_parent=x.parent.iloc[change.argmax()]))
    return pd.concat(metrics),pd.concat(decisions),pd.concat(bins),pd.DataFrame(checks)

def ap_verdict(value,low,high,valid):
    if valid < 1000 or not np.isfinite([value,low,high]).all():
        return "inconclusive (unsupported)"
    if low>high:raise ValueError("Reversed bounds")
    if low>0:return "higher AP"
    if high<0:return "lower AP"
    return "inconclusive"

def predictions():
    done=ROOT/"runs/G7/COMPLETE.txt"
    if not done.is_file():raise PermissionError("A completed one-time G7 run is required")
    f=OUT/"final_predictions.csv"
    if hashlib.sha256(f.read_bytes()).hexdigest()!=done.read_text().split()[-1]:raise ValueError("Prediction cache mismatch")
    return pd.read_csv(f,float_precision="round_trip")

if __name__=="__main__":
    with run(7,"7.2","configs/recall_candidate.json"):
        from registry_audit import future_from_cache
        z=predictions()
        m,o,b,d=tables(z)
        rc,rd,rm=future_from_cache(z)
        for df,kind in [(rc,"calls"),(rd,"recall_differences"),(rm,"mix")]:save(df,"final_registry_"+kind+".csv")
        a=m[m.group.eq("primary")&m.metric.eq("AP")&m.arm.eq("final")&m.comparison.eq("minus_baseline")].iloc[0]
        v=ap_verdict(a.value,a.low,a.high,a.valid)
        checks=d[d.group.eq("primary")] if "group" in d else d
        fragile=bool((checks.iloc[0].min_delta<=0 if a.value>0 else checks.iloc[0].max_delta>=0)) if len(checks) else None
        write(OUT/"final_AP_verdict.json",json.dumps(dict(contrast="final minus baseline",decision=v,
            paired=a["summary"],valid=int(a.valid),deletion_loses_sign=fragile),indent=2))
        for df,stem in [(m,"metrics"),(o,"calls"),(b,"bins"),(d,"deletions")]:save(df,"final_"+stem+".csv")
        for key,g in b.groupby("group"):reliability_plot(g,"Final reliability · "+key,"final_reliability_"+key)
        print(m[(m.arm=="final")&(m.metric=="AP")][["group","comparison","summary"]])
