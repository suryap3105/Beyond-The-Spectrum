"""Diagnose the old chronological result before fitting either new head."""
from common7 import *
def ranking(q,score):
    y=q.truth.eq("Ibc").values
    cc=q.truth.ne("Ia").values
    prior=y.mean()
    w=np.where(y,.083/prior,.917/(1-prior))
    return dict(n=len(y),ibc=y.sum(),prevalence=prior,AP=average_precision_score(y,score),
          AP083=average_precision_score(y,score,sample_weight=w),AUC=roc_auc_score(y,score),
          envelope_AP=average_precision_score(y[cc],score[cc]),
          partial_AUC=roc_auc_score(y,score,max_fpr=32/1410),
          partial_secondary=roc_auc_score(y,score,max_fpr=56/1410))
def associations(x,s,panels):
    # Mann-Whitney placements and their independent-parent variance.
    fields="n span snr color dc_rate r_fade_rate r_dm15 peak_sd".split()
    rows=[]
    for panel,q in panels.items():
        data=x.loc[q.index,fields].join(s[["increment","B"]])
        for field,v in data.items():
            a=v[q.truth=="Ibc"].dropna().to_numpy()
            b=v[q.truth!="Ibc"].dropna().to_numpy()
            if min(len(a),len(b))<2:continue
            d=(a[:,None]>b).astype(float)+.5*(a[:,None]==b)
            var=d.mean(0).var(ddof=1)/len(b)+d.mean(1).var(ddof=1)/len(a)
            rows.append(dict(panel=panel,feature=field,positive=len(a),negative=len(b),AUC=d.mean(),SE=np.sqrt(var)))
    out=pd.DataFrame(rows)
    base=out[out.panel.eq("development")].set_index("feature")
    out["delta"]=out.AUC-out.feature.map(base.AUC)
    se=np.hypot(out.SE,out.feature.map(base.SE))
    out["low"]=out.delta-1.96*se
    out["high"]=out.delta+1.96*se
    out.loc[out.panel.eq("development"),["low","high"]]=np.nan
    save(out,"feature_associations.csv")
    return out

def run():
    check(O/"error_lock.json")
    p,neg,panels=populations()
    x=features()
    s=means()
    s["increment"]=s.B-s.A
    assoc=associations(x,s,panels)
    single=pd.read_csv(B/"single_rotation_scores.csv.gz").groupby("oid")[["H","half_balanced"]].mean()
    single.columns=["A","B"]
    single["increment"]=single.B-single.A
    measures=[];dist=[];cov=[];gains=[]
    panels=dict(panels,chronological_single=panels["chronological"])
    for name,q in panels.items():
        a=(single if name=="chronological_single" else s).loc[q.index]
        y=q.truth.eq("Ibc").values
        for method in "AB":
            score=a[method].values
            r=ranking(q,score)
            for b in CAP:
                t=threshold(s.loc[neg,method].values,b)
                fixed=score>t
                rt=threshold(score[~y],b)
                matched=score>rt
                measures.append(dict(panel=name,method=method,budget=b,**r,
                  rank_cut=rt,fixed_cut=t,rank_TP=sum(matched&y),rank_FP=sum(matched&~y),
                  fixed_TP=sum(fixed&y),fixed_FP=sum(fixed&~y)))
                for i in np.flatnonzero(y):
                    gains.append(dict(panel=name,method=method,budget=b,oid=q.index[i],parent=q.parent.iloc[i],
                        branch=q.branch.iloc[i],rank_margin=score[i]-rt,fixed_margin=score[i]-t))
        for group,ix in {"all":np.ones(len(q),bool),"negative":~y,"Ibc":y,"Ia":q.truth.eq("Ia").values,
                         "II":q.truth.eq("II").values,"Ic_BL":q.branch.eq("Ic_BL").values,
                         "ordinary":q.branch.isin(["Ib","Ic"]).values}.items():
            if not ix.any():continue
            for field in a:
                values=a.loc[ix,field].to_numpy()
                dist.append(dict(panel=name,group=group,score=field,n=len(values),
                     **dict(zip(["q10","median","q90","q95","q99","max"],np.quantile(values,[.1,.5,.9,.95,.99,1])))))
            z=x.loc[q.index[ix]]
            for k in "n span snr pairs color err dc dc_rate r_fade_rate r_dm15 peak_sd inside".split():
                v=z[k].dropna()
                cov.append(dict(panel=name,group=group,feature=k,n=len(z),measured=len(v),support=len(v)/len(z),
                         median=v.median() if len(v) else np.nan,q25=v.quantile(.25),q75=v.quantile(.75)))
    save(measures,"temporal_metrics.csv");save(dist,"score_distributions.csv")
    save(cov,"feature_distributions.csv");save(gains,"positive_margins.csv")
    z=pd.DataFrame(measures)
    z=z[z.panel.isin(["development","chronological"]) & z.budget.isin(["binding","secondary"])]
    lines=["# Temporal transfer before refitting","",
           "Only the corrected A and B scores are used here. The 2025 history has already been inspected. The ranking cut is computed with the evaluation labels. The fixed cut comes exclusively from 295 threshold negatives. AP083 weights the two classes to 8.3% prevalence. Partial AUC is the standardized ROC area through 32/1410 FPR with 0.5 as the random reference.","",
           "| Panel | Model | Prevalence | AP | AP083 | Ibc vs II AP | Partial AUC |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in z[z.budget.eq("binding")].itertuples():
        lines.append(f"| {r.panel} | {r.method} | {r.prevalence:.2%} | {r.AP:.3f} | {r.AP083:.3f} | {r.envelope_AP:.3f} | {r.partial_AUC:.3f} |")
    lines+=["","| Panel | Model | Budget | Evaluation cut | Frozen cut | Ranking TP / FP | Frozen TP / FP |","|---|---|---|---:|---:|---:|---:|"]
    for r in z.itertuples():
        lines.append(f"| {r.panel} | {r.method} | {r.budget} | {r.rank_cut:.3f} | {r.fixed_cut:.3f} | {r.rank_TP} / {r.rank_FP} | {r.fixed_TP} / {r.fixed_FP} |")
    lines+=["","## What changes over time","",
            "Comparisons below use measured-only medians with support counts. Increment means B minus A. A change in these conditional summaries can reflect subtype mix or observing policy as well as a changed relationship between features and labels.",
            "","| Feature | Development Ibc | Development negatives | Chronological Ibc | Chronological negatives |",
            "|---|---:|---:|---:|---:|"]
    f=pd.DataFrame(cov).set_index(["feature","panel","group"])
    d=pd.DataFrame(dist).set_index(["score","panel","group"])
    for k in ["n","span","snr","color","dc","r_dm15","peak_sd","increment","B"]:
        row=[k]
        for key in ["development","chronological"]:
            for group in ["Ibc","negative"]:
                if k in ["increment","B"]:
                    a=d.loc[(k,key,group)]
                    row.append(f"{a['median']:.3f}")
                else:
                    a=f.loc[(k,key,group)]
                    row.append(f"{a['median']:.3f} ({int(a.measured)}/{int(a.n)})" if a.measured else "unmeasured")
        lines.append("| "+" | ".join(row)+" |")
    b=z[z.budget.eq("binding")&z.method.eq("B")].set_index("panel")
    lines+=["",f"B's binding ranking recall changes from 15/45 to 2/22. At a constant class prior its AP changes from {b.at['development','AP083']:.3f} to {b.at['chronological','AP083']:.3f}. The binding gain over H shrinks to one event and the secondary gain to two. Ranking weakens in absolute terms. The fixed cuts discard another one and six ranked Ibc respectively. The score scale and the ranking both matter.",
            "",f"At the 99th percentile of negatives B moves from {d.loc[('B','development','negative'),'q99']:.3f} to {d.loc[('B','chronological','negative'),'q99']:.3f}. Only six of 1,121 chronological negatives exceed the binding cut against an allowance of 25. A positive monotone calibration alone cannot change this if its cutoff is recomputed by the same negative order statistic.",
            "","The two panels differ in composition. Development contains 34 ordinary Ib/Ic. The chronological panel has none and instead includes 16 Ic-BL, three Ibn and three unspecified Ibc. Five rotations are averaged externally versus one held-out rotation per development parent. The later panel has only four censored in-scope positives. Type selection, aggregation and incomplete histories prevent causal attribution. Neither these data nor the 41 selected additions are an independent validation.",
            "","[Full metrics](temporal_metrics.csv) · [Score distributions](score_distributions.csv) · [Feature distributions](feature_distributions.csv) · [Individual margins](positive_margins.csv)"]
    single_stats=pd.DataFrame(measures).query("panel=='chronological_single' and budget=='binding' and method=='B'").iloc[0]
    lines+=["","## Aggregation and feature relationships","",
            f"A single rotation assigned by identifier before scoring gives historical B AP {single_stats.AP:.3f}, AP083 {single_stats.AP083:.3f}, partial AUC {single_stats.partial_AUC:.3f}, and {single_stats.fixed_TP}/{single_stats.fixed_FP} TP/FP at the same binding cut. This checks how much of the transfer gap might depend on averaging five rotations.",
            "", "Each entry below compares a measured Ibc value with a measured negative value. AUC is the probability the Ibc value is higher, with ties worth half. The interval for the change uses the variance of per-parent placements in two disjoint samples. It is approximate, conditional on the fitted scores, and unadjusted for multiple comparisons. Availability and subtype mix can change these comparisons even if the physics is unchanged.",
            "", "| Feature | Development AUC | Later AUC | Change, approximate 95% interval |",
            "|---|---:|---:|---:|"]
    for t in assoc.query("panel=='chronological'").itertuples():
        lines.append(f"| {t.feature} | {t.AUC-t.delta:.3f} | {t.AUC:.3f} | {t.delta:+.3f} [{t.low:+.3f}, {t.high:+.3f}] |")
    lines+=["","[Measured sample counts and associations](feature_associations.csv). A threshold change alone cannot recover the development ranking at the same false-positive rate. These diagnostics cannot establish a causal change in the conditional label distribution."]
    note("\n".join(lines),"temporal_transfer_report.md")
    print("\n".join(lines[:17]))
    seal("temporal_lock",[W/"temporal7.py",O/"error_lock.json",O/"temporal_transfer_report.md",O/"temporal_metrics.csv",
         O/"feature_associations.csv",O/"feature_distributions.csv",O/"score_distributions.csv",O/"positive_margins.csv"])
if __name__=="__main__":run()
