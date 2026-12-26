from phase2 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def read(name):
    return pd.read_csv(OUT/(name+".csv"))
def plots():
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"axes.axisbelow":True,"grid.color":"#dbe2e9","grid.linewidth":.6})
    def store(fig,key):
        fig.tight_layout()
        fig.savefig(ROOT/"figures"/(key+".pdf"),metadata={"CreationDate":None,"ModDate":None,"Author":"Surya"})
        plt.close(fig)
    q=read("period_auc").iloc[0]
    pred=read("period_oof")
    f,t,_=roc_curve(pred.period,pred.score)
    fig,ax=plt.subplots(figsize=(5,4))
    ax.plot([0,1],[0,1],"--",color="#727a84")
    ax.plot(f,t,color="#0072B2",lw=2)
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Can the features identify the later panel?")
    ax.text(.33,.14,fmt(q.auc,[q.low,q.high])+"\nROC AUC and 95% interval",fontsize=9,transform=ax.transAxes)
    store(fig,"period_roc")
    g=read("period_top20").iloc[::-1]
    fig,ax=plt.subplots(figsize=(6.7,5.4))
    ax.barh(g.feature,100*g.mean_gain,color=["#0072B2" if x.startswith("H") else "#D55E00" for x in g.feature])
    ax.set(xlabel="Mean share of period classifier gain (%)",title="Which inputs distinguish the historical panels?")
    store(fig,"feature_drift")
    y=read("survey_year")
    fig,axs=plt.subplots(2,1,figsize=(7.2,4.6),sharex=True)
    axs[0].bar(y.year,y.median_visits,color=["#0072B2"]*(len(y)-1)+["#D55E00"])
    axs[0].set(ylabel="Median visits",title="Retained g and r histories by trigger year")
    for r in y.itertuples():
        axs[0].text(r.year,r.median_visits+.5,str(r.N),ha="center",fontsize=8)
    axs[0].set_ylim(0,23)
    axs[0].text(.015,.9,"Numbers above bars count objects",transform=axs[0].transAxes,fontsize=8)
    for col,color,name in [("gap50","#0072B2","Median"),("gap90","#D55E00","90th percentile")]:
        axs[1].plot(y.year,y[col],color=color,marker="o",label=name)
    axs[1].set(xlabel="Trigger year",ylabel="Visit gap (days)",xticks=y.year)
    axs[1].legend(loc="best",frameon=False,ncol=2,fontsize=8)
    store(fig,"cadence")
def report():
    q=read("period_auc").iloc[0]
    a=read("ablation")
    t=read("selection_shift")
    s=read("survey_year")
    ks=read("ks_exact").set_index("feature")
    gain=read("period_top20")[["feature","mean_gain"]]
    accepted=[k for k,g in a.groupby("model") if k in ("drop5","drop10","drop20") and (g.family_low>0).all()]
    w=read("shared_support")
    w.fisher_other=w.fisher_other.map(lambda x:"" if pd.isna(x) else f"{x:.6f}")
    write(OUT/"phase2_drift_report.md",f"""# What changed between the historical panels?
Surya | Retrospective drift diagnosis

Both panels are development data. We can distinguish their origins very well. The physical cause of the transfer failure remains unidentified.

## Ranked explanations

1. **Selection and subtype shift.** Ordinary Ib/Ic fell from {t.share.iloc[0]} to {t.share.iloc[1]} of the positive class (two-sided exploratory Fisher p = {t.Fisher_p.iloc[0]:.4g}). The separate {len(read('prior_supplement'))}-event ordinary subset matches the prior registry veto. The later study excluded prior identities, while the supplement deliberately revisited them. This alters which positives are available. It cannot by itself explain B's decline within the remaining mix. Subtype frequencies inside that mix still differ.
2. **Observation selection and feature construction.** The original development manifest selects sparse parents. Later entries were screened differently. Median visit counts changed from {ks.loc['B_n','median_old']:g} to {ks.loc['B_n','median_later']:g} and precise color pairs from {ks.loc['B_precise','median_old']:g} to {ks.loc['B_precise','median_later']:g}. The largest gain feature, {gain.feature.iloc[0]}, measures uncertainty in a fitted age. Earlier H uses native scheduled views with pre-trigger limits and a held-out rotation. Later H uses public detections with no limits and five averaged rotations. Period discrimination can reflect the data pipeline. These panels do not identify a change in telescope performance.
3. **Calendar cadence, filter mix and depth.** Observed gaps vary across years. Only {int(s.loc[s.year==2024,'N'].iloc[0])} observations of distinct parents enter the 2024 summary. The later depth field is missing. The available depths cannot establish limiting-magnitude drift. Band i was never retained and its absence is not an observing fraction of zero.
4. **Sampling variability and dependence.** Only one later Ibc detection supports either recall. H remains inconclusive. Shared reference products and correlated predictions can defeat object-level inference. No causal attribution is warranted.

## Adversarial validation

Five stratified held-out folds on {int(q.n)} distinct parents produced period ROC AUC {fmt(q.auc,[q.low,q.high])}. The range after single deletions was {q.loo_min:.5f} to {q.loo_max:.5f}. The interval resamples held-out parent scores {int(q.valid)} times. It conditions on trained predictors and does not cover retraining uncertainty.

The design uses the 121 H inputs and the B forest fields plus the phase spread. The B auxiliary fields are deterministic transformations of these inputs and were checked against their archive. No score or calendar field is a predictor. The earlier guard matrix did not reproduce H. The original scheduled H views with pre-trigger limits passed the [all-rotation check](H_replay_check.csv). No drift fit used the failed matrix.

{md(gain.round(5))}

The exact two-sided finite-value KS screen flagged {ks.p_BH.lt(.05).sum()} of {ks.p.notna().sum()} evaluable features at BH 0.05. The [first calculation](ks.csv) flagged {read('ks').p_BH.lt(.05).sum()} using asymptotic probabilities, including impossible zeros with a single finite earlier value. The [correction](ks_exact.csv) follows the dated addendum. Discreteness, missingness and very small supports limit interpretation. See [yearly cadence](survey_year.csv) and [class counts](classes_year.csv). Gaps pool consecutive visits, including same-night pairs. Depth uses the median of recorded per-parent medians. Redshifts come from BTS and omit unavailable values.

## Subtype support check

{md(w)}

Post hoc analysis after inspecting the counts. The other category excludes ordinary Ib and Ic. Fisher p compares only the two other rows per arm. The supplement is selected and kept separate. Estimates with fewer than five detections are particularly fragile.

## Refit of the B correction

{md(a[['panel','model','AP','delta','recall','FP']])}

All brackets denote 95% intervals. AP uses paired parent bootstrap draws. Recall uses Wilson limits. Delta subtracts the zero-removal refit. Archived B is context only. Each of three ablations removes the highest-ranked eligible B inputs and their direct auxiliary copies in each training fold. H remains frozen. Structural support checks remain in place. Domain ranking uses other folds' period labels, including unlabeled later covariates. No held-out parent enters its ranking or correction fit. Offset fitting uses development labels in the same H rotation. Forest parents are disjoint. Cuts remain fixed. Fold membership and reweighting differ from archived B.

Variants passing both panels and the multiplicity rule: {accepted or 'none'}. See [adjusted intervals and single-deletion ranges](ablation.csv) and [fold-specific fields](ablation_features.csv). The feature removals address only B's correction and cannot remove drift encoded inside H. Treat differences with intervals spanning zero as inconclusive.

[ROC](../figures/period_roc.pdf) · [Gain](../figures/feature_drift.pdf) · [Cadence](../figures/cadence.pdf)
""".replace("Variants passing both panels and the multiplicity rule:", "The variants passing both panels and the multiplicity rule were"))
if __name__=="__main__":
    with run(2,"2.7"):
        plots()
        report()
