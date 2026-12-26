"""Consistent parent-level reports with paired bootstrap, operating calls and reliability."""
from approved import *
from protocol import paired,reliability,calls
from metrics import fmt,ranks,prop
from g4_amendment import pool_predictions
import pandas as pd,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def readarm(name):
    t=pd.read_csv(OUT/("oof_"+name+".csv"),float_precision="round_trip")
    pool_predictions(t)
    return t.set_index("parent",verify_integrity=True).sort_index()

def omission(y,s):
    y=np.asarray(y,int);s=np.asarray(s,float)
    n=len(y)
    out=[]
    for start in range(0,n,64):
        j=np.arange(start,min(start+64,n))
        w=np.ones((len(j),n),np.int16)
        w[np.arange(len(j)),j]=0
        out.append(ranks(y,s,w,"AP"))
    return np.concatenate(out)

def interval_string(row):
    return fmt(row.value,[row.low,row.high]) if row.supported else "undefined or insufficient draws"

def reliability_plot(data,title,filename):
    arms=list(data.arm.unique())
    fig,axes=plt.subplots(1,len(arms),figsize=(3*len(arms),3.1),sharey=True,squeeze=False)
    for arm,ax in zip(arms,axes[0]):
        t=data[(data.arm==arm)&(data.n>0)]
        ax.plot([0,1],[0,1],"--",color="#707988",lw=1)
        if len(t):
            ax.errorbar(t["mean"],t.observed,yerr=np.clip(np.array([t.observed-t.low,t.high-t.observed]),0,1),
                     fmt="o",capsize=2,color="#0072B2",ms=4)
        ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel="Mean forecast",title=arm)
        ax.grid(alpha=.18)
    axes[0,0].set_ylabel("Observed Ibc fraction")
    fig.suptitle(title,fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT/"figures"/(filename+".pdf"),metadata={"Author":"Surya","CreationDate":None,"ModDate":None})
    plt.close(fig)

def sample(name,z,arms,reference,groups=None):
    metrics=[]; ops=[]; bins=[]; sensitivity=[]
    if groups is None:
        p,h=pool_predictions(z)
        groups=[("primary",p),("all_years",z)]+[(str(y),t) for y,t in z.groupby("fold")]
    for label,t in groups:
        if not len(t):continue
        t=t.sort_values("parent")
        table=t[["parent","y",*arms]].copy()
        results=paired(table,reference)
        results["summary"]=[interval_string(row) for row in results.itertuples()]
        metrics.append(results.assign(group=label,parents=len(t),positive=int(t.y.sum())))
        refloo=omission(t.y,t[reference]) if label in ("primary","final") else None
        for k in arms:
            a=calls(t.y,t[k+"_call"])
            a["call_recall"]=prop(a["TP"],a["TP"]+a["FN"])
            a["call_precision"]=prop(a["TP"],a["TP"]+a["FP"])
            ops.append(dict(group=label,arm=k,**a))
            bins.append(reliability(t.y,t[k]).assign(group=label,arm=k))
            if refloo is not None:
                loo=refloo if k==reference else omission(t.y,t[k])
                delta=loo-refloo
                sensitivity.append(dict(arm=k,reference=reference,min_AP=loo.min(),max_AP=loo.max(),min_delta=delta.min(),max_delta=delta.max(),
                    worst_parent=t.parent.iloc[delta.argmin()],best_parent=t.parent.iloc[delta.argmax()]))
    m=pd.concat(metrics,ignore_index=True)
    o=pd.DataFrame(ops)
    b=pd.concat(bins,ignore_index=True)
    save(m,name+"_metrics.csv")
    save(o,name+"_calls.csv")
    save(b,name+"_bins.csv")
    save(pd.DataFrame(sensitivity),name+"_deletion.csv")
    reliability_plot(b[b.group.isin(["primary","final"])],"Ibc reliability with Wilson 95% intervals",name)
    return m,o

def report_table(m,o,label="primary"):
    rows=m[(m.group==label)&(m.comparison=="estimate")].pivot(index="arm",columns="metric",values="summary")
    return rows[["AP","pAUC","Brier","R_at_P50","P_at_R50"]].join(o[o.group==label].set_index("arm")[["call_recall","call_precision"]]).reset_index()

def merge(names):
    z=None
    for name in names:
        frame=readarm(name)
        if z is None:z=frame[["oid","fold","y"]].copy()
        assert frame[["oid","fold","y"]].equals(z[["oid","fold","y"]])
        z[name]=frame.score
        z[name+"_call"]=frame.call
    return z.reset_index()

def baselines():
    names=["prior","logit","villar"]
    z=merge(names)
    h=pd.read_csv(OUT/"frozen_dev.csv",float_precision="round_trip")
    common=z.merge(h.loc[h.reason=="supported",["parent","oid","fold","family","H","B","H_call","B_call"]],
                      on=["parent","oid","fold"],validate="one_to_one")
    assert common.family.eq("Ibc").astype(int).equals(common.y)
    m,o=sample("baseline",z,names,"villar")
    x,r=sample("common",common,[*names,"H","B"],"B")
    full=report_table(m,o)
    ctx=report_table(x,r)
    print(full[["arm","AP"]].to_string(index=False),ctx[["arm","AP"]].to_string(index=False),sep="\n")
    support=pd.read_csv(OUT/"villar_support.csv")
    tuning=pd.read_csv(OUT/"tuning_villar.csv").query("selected")
    total=support.N.sum()
    both=support.loc[support.g_status.eq("ok")&support.r_status.eq("ok"),"N"].sum()
    fold=m[(m.group.str.isnumeric())&(m.comparison=="estimate")&(m.metric=="AP")].pivot(index="group",columns="arm",values="summary")
    write(OUT/"phase5_baselines.md",f"""# Development baselines | Surya

The [amended protocol](../preregistration/PREREG_0.8_G4_v2.md) governs these retrospective estimates. AP is the primary ranking metric. All brackets denote 95% intervals. We use {REP} matched bootstrap draws per parent cohort for ranking, Brier score and empirical curve points. Fixed-cut recall and precision use Wilson limits. An unattainable curve point or absent predicted positives can leave a metric undefined. Rows with fewer than five positives or detections are fragile. Exact counts, conditional Wilson bounds, valid draws and paired differences appear in the linked data.

## All eligible rolling validation objects in 2020–23

{md(full)}

[Complete metrics and paired changes](baseline_metrics.csv) · [Fixed cutoffs](baseline_calls.csv) · [Reliability bins](baseline_bins.csv) · [Individual deletion sensitivity](baseline_deletion.csv)

## Common support for frozen models

{md(ctx)}

[Paired differences from B](common_metrics.csv) · [Decisions](common_calls.csv) · [Exclusions](HB_coverage.csv) · [Individual deletion sensitivity](common_deletion.csv)

The three new baselines use only past labels. H and B use historical frozen parameters learned across dates and were scored with native alert-only inference. Their results here are retrospective reference scores. The comparison excludes original training and cutoff identities. Different support changes prevalence, so comparisons across these tables are inappropriate. The first year has no eligible H/B positives.

## Fold AP, including the separate first fold

{md(fold.reset_index())}

The first fold contributes no decisions to tuning or pooled selection. Its unaugmented tree forecast is constant. Other constant fits, fallback configurations and training sizes are reported in [the grid audit](tuning_villar.csv). Only {both} of {total} parents have successful fits in both bands. Failed parameters remain missing and all objects remain eligible. The baseline therefore includes a missingness signal. No threshold can be learned before an eligible historical validation year exists.

{md(tuning[["year","inner_parents","leaves","trees","constant_prediction","max_leaves"]])}

Published results appear [separately](literature.md) because their class and decision rules differ. See also the [additional preprint checks](../paper/CITATIONS.md). The pooled validation analysis cannot qualify a future deployment.
""")
if __name__=="__main__":
    approved()
    with run(5,"5.4-metrics",PLAN):baselines()
