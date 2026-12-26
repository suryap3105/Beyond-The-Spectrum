"""Matched chronological ablations and descriptive diagnostics after freezing V9.9."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from v99_protocol import ROOT,V98,CL,SEED,csv,save_json,sha,DESIGN
from v99_frontier import frontier,metrics
from v98_protocol import PROTOCOL as FROZEN_DESIGN

DEC={**dict(zip(CL,range(3))),"abstain":-1}
def arrays(t):
    return t.truth.map(CL.index).to_numpy(),t[CL].to_numpy(),t.decision.map(DEC).to_numpy()
def measure(t):
    y,p,d=arrays(t);m=metrics(y,p,d)
    m["precision"]=m["TP"]/max(1,m["TP"]+m["FP"])
    m["accuracy"]=np.mean(y==d)
    m["FPR_upper95"]=beta.ppf(.95,m["FP"]+1,len(t)-m["Ibc"]-m["FP"]) if len(t)-m["Ibc"]>m["FP"] else 1.
    return m

def boot_values(t,draws):
    y,p,d=arrays(t);pos=y==2;order=np.argsort(-p[:,2],kind="stable")
    ends=np.r_[np.flatnonzero(np.diff(p[order,2])!=0),len(y)-1]
    w=draws[:,order]
    tp=np.cumsum(w*pos[order],axis=1)[:,ends];fp=np.cumsum(w*(~pos[order]),axis=1)[:,ends]
    recall=tp/pos.sum();precision=tp/np.maximum(1,tp+fp)
    ap=(np.diff(recall,axis=1,prepend=0)*precision).sum(1)
    low=np.where(fp<=(~pos).sum()*.02,recall,0).max(1)
    loss=-np.log(p[np.arange(len(y)),y].clip(1e-15))
    classloss=[];f1=[]
    for k in range(3):
        m=y==k;classloss.append(draws@(m*loss)/m.sum())
        f1.append(2*(draws@((d==k)&m))/np.maximum(1,draws@(d==k)+m.sum()))
    return np.column_stack([ap,low,np.mean(classloss,axis=0),draws@loss/len(y),np.mean(f1,axis=0),draws@(d==y)/len(y)])
def paired(t,b,n=500):
    t=t.sort_values("object_id");b=b.set_index("object_id").loc[t.object_id].reset_index()
    if not t.object_id.is_unique or not np.array_equal(t.truth,b.truth):raise ValueError("Bootstrap identities/labels differ")
    y=t.truth.map(CL.index).values;rng=np.random.default_rng(SEED);d=[]
    for start in range(0,n,32):
        w=np.empty((min(n-start,32),len(y)),dtype=int)
        for k in range(3):
            mask=y==k;count=mask.sum()
            w[:,mask]=rng.multinomial(count,np.full(count,1/count),len(w))
        d.append(boot_values(t,w)-boot_values(b,w))
    qs=np.quantile(np.vstack(d),[.025,.975],axis=0)
    keys=["AP","low","balanced_loss","log_loss","macro_F1","accuracy"]
    return {k+"_"+direction:qs[i,j] for i,direction in enumerate(["lo","hi"]) for j,k in enumerate(keys)}
def lock():
    seal=ROOT/"deployment/forecast_seal.json"
    for manifest in [seal,ROOT/"deployment/input_seal.json"]:
        for path,digest in json.loads(manifest.read_text()).items():
            if sha(path)!=digest:raise ValueError("Seal mismatch "+path)
    return sha(seal)
def run():
    seal=lock();c=pd.read_csv(ROOT/"chronology/selected.csv.gz")
    if c.parent.duplicated().any():raise ValueError("Overlapping outer assessments")
    t=pd.read_csv(ROOT/"sealed/future.csv.gz")
    lab=pd.read_csv(V98/"independent_evaluation/labels.csv").rename(columns={"type":"subtype"})
    t=t.merge(lab[["object_id","parent","truth","subtype"]],on=["object_id","parent"],how="left",validate="one_to_one")
    csv(t,"diagnostics/later_forecasts.csv.gz")
    t=t[t.truth.isin(CL)];future=t[t.Q_D&t.redshift.gt(0)]
    stage=pd.read_csv(ROOT/"chronology/arm_forecasts.csv.gz");performance=[];contrasts=[];curves=[];cal=[];conf=[]
    def register(sample,model,g,detail=False):
        row=dict(sample=sample,model=model,**measure(g));performance.append(row)
        if detail:
            curves.append(frontier(g.truth.eq("Ibc"),g.Ibc).assign(sample=sample,model=model))
            for cls in CL:
                bins=np.minimum((g[cls]*10).astype(int),9)
                for k,idx in g.groupby(bins).groups.items():
                    part=g.loc[idx]
                    cal.append(dict(sample=sample,model=model,family=cls,bin=k,n=len(part),predicted=part[cls].mean(),observed=part.truth.eq(cls).mean()))
            counts=g.groupby(["truth","subtype","decision"],dropna=False).size().rename("n").reset_index()
            conf.append(counts.assign(sample=sample,model=model))
        return row
    def contrast(sample,name,a,b):
        if set(a.object_id)!=set(b.object_id):raise ValueError("Unmatched population")
        ma=measure(a);mb=measure(b)
        contrasts.append(dict(sample=sample,comparison=name,n=len(a),**{"delta_"+k:ma[k]-mb[k] for k in ["AP","low","balanced_loss","log_loss","macro_F1","accuracy","recall","FPR","Ia_recall","II_recall"]},**paired(a,b)))
    register("chronological","V9.9",c,True)
    for name,g in stage.groupby("stage"):
        for role,x in g.groupby("role"):
            register("chronological",name+" "+role,x,True)
        if name.startswith("redshift_"):
            if name!="redshift_none":
                contrast("chronological",name+" minus none",g,stage[stage.stage.eq("redshift_none")])
        else:
            a=g[g.role.eq("trial")];b=g[g.role.eq("control")]
            contrast("chronological",name+" trial minus control",a,b)
    contrast("chronological","R9 cumulative trial minus control",c,stage[stage.stage.eq("R1")&stage.role.eq("control")])
    for pop,g in [("later Q_D",future),("later Q_U",t[t.Q_U&t.redshift.gt(0)]),("later enrolled",t)]:
        register(pop,"V9.9",g,True)
    prev=pd.concat([pd.read_csv(p) for p in sorted((V98/"baseline_reproduction").glob("future_v97_*.csv.gz"))])
    path=Path("results/phase_v97/ztf")
    historic=pd.concat([pd.read_csv(path/f"pred_three_full_{i}.csv.gz").query("model=='PHASE' and view=='full'") for i in range(10)])
    for pop,selected,folds,v97 in [("chronological",c,range(10),historic),("later Q_D",future,[-1],prev)]:
        for name,template in [("V9.7",None),("V9.8","selected_full_{}"),("SP_R8","three_full_{}_SP_R8")]:
            base=v97 if template is None else pd.concat([pd.read_csv(V98/"sealed_forecasts"/(template.format(f)+".csv.gz")) for f in folds])
            matched=selected[["object_id","truth","subtype"]].merge(base[["object_id",*CL,"decision"]],validate="one_to_one")
            register(pop,name+" frozen",matched,True);contrast(pop,"V9.9 minus "+name,selected,matched)
    csv(pd.DataFrame(performance),"diagnostics/metrics.csv");csv(pd.DataFrame(contrasts),"diagnostics/paired.csv")
    csv(pd.concat(curves),"diagnostics/precision_recall.csv.gz");csv(pd.DataFrame(cal),"diagnostics/reliability.csv")
    sub=pd.concat(conf);csv(sub,"diagnostics/subtype_confusion.csv");csv(sub.groupby(["sample","model","truth","decision"]).n.sum().reset_index(),"diagnostics/class_confusion.csv")
    gates=[]
    for sample in ["chronological","later Q_D"]:
        row=next(x for x in performance if x["sample"]==sample and x["model"]=="V9.9")
        bound=next(x["log_loss_hi"] for x in contrasts if x["sample"]==sample and x["comparison"]=="V9.9 minus V9.7")
        for milestone,spec in {**FROZEN_DESIGN["milestones"],"additional":{**FROZEN_DESIGN["milestones"]["additional"],"paired_loss_upper":.025}}.items():
            for key,target in spec.items():
                value=bound if key=="paired_loss_upper" else row["low" if key=="recall_at_02_FPR" else key]
                passed=value<=target if key in ["FPR","log_loss","balanced_loss","paired_loss_upper"] else value>=target
                if milestone=="final" and key=="FPR":passed=value<target
                gates.append(dict(sample=sample,milestone=milestone,metric=key,value=value,threshold=target,passes=bool(passed)))
    csv(pd.DataFrame(gates),"diagnostics/gates.csv")
    roster=pd.read_csv(ROOT/"sealed/prospective.csv.gz")
    save_json("decision.json",dict(version="PHASE-ZTF V9.9",promoted=False,independent_opened=False,independent_enrolled_at_freeze=len(roster),minimum_qualified_independent_Ibc=100,
        reason="Prospective evaluation pending. Previously opened 2025–November 2026 results are diagnostic.",forecast_seal_sha256=seal))
if __name__=="__main__":run()
