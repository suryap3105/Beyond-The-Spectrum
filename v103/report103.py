"""Generate numerical findings from the frozen V10.3 evidence."""
from core103 import *
from cal103 import candidate,key
from prospective import GATES,OPEN,MINIMUM
def read(k):return pd.read_csv(R/(k+".csv"))
def table(df):
    def fmt(x):
        if isinstance(x,float):return f"{x:.4f}" if np.isfinite(x) else "—"
        return str(x)
    return "\n".join("| "+" | ".join(map(fmt,line))+" |" for line in [df.columns,["---"]*len(df.columns),*df.itertuples(index=False,name=None)])
def main():
    checkseal()
    df=read("metrics")
    s=read("screen")
    p=read("paired")
    fi=read("fits")
    cf=read("calibration_fits")
    re=read("replay")
    e=read("effects")
    gates=read("gates")
    feas=read("feasibility")
    rank=read("ranking_errors")
    ri=read("role_intervals")
    draws=read("role_draws")
    names={key(f):f+" pooled" for f in D["families"]}
    names.update({candidate(f):f+" challenger" for f in D["families"]})
    def pick(cohort,groups):
        a=df[(df.cohort==cohort)&df.group.isin(groups)&df.key.isin(names)].copy()
        a["policy"]=a.key.map(names)
        return a.sort_values(["group","policy"])
    def point(group,k):
        return df[(df.cohort=="later")&(df.group==group)&(df.key==k)].iloc[0]
    def delta(fam):
        return point("usable",candidate(fam)).AP-point("usable",key(fam)).AP
    c=point("enrolled","F0")
    l=point("enrolled","F0_then_"+candidate("lgb"))
    v=point("enrolled","F0_then_V102_lgb__full")
    need=int(np.ceil(l.Ibc*GATES["recall"][0]))
    cols=["group","policy","Ibc","TP","FP","recall","precision_083","AP","low","loss","brier","ECE"]
    pr=p[(p.factor=="complete")&(p.view=="blind")&p.group.isin(["original","usable","extra"])&p.metric.isin(["AP","recall"])]
    eff=e[(e.view=="blind")&(e.group=="usable")]
    pl=read("population")
    ft=feas.copy()
    ft["cut"]=ft.cut.map(lambda x:"no calls" if x>1 else f"{x:.4f}")
    rows=[]
    for f in D["families"]:
        for view in D["features"]:
            for k,fn in [("pooled",key),("challenger",candidate)]:
                u=point("usable",fn(f,view=view))
                a=point("extra",fn(f,view=view))
                rows.append(dict(family=f,view=view,policy=k,usable_AP=u.AP,usable_low=u.low,extra_AP=a.AP,extra_TP=a.TP,extra_FP=a.FP))
    labels={"F0":"F0 alone","F0_then_V102_lgb__full":"V10.2 full LightGBM"}
    for fam in D["families"]:
        for z in ["blind","base","peak","rich","full"]:
            labels["F0_then_"+candidate(fam,z)]=fam+" "+z+" challenger"
    branches=[]
    for k,label in labels.items():
        a=point("enrolled",k)
        branches.append(dict(fallback=label,supported=a.supported,TP=a.TP,FP=a.FP,recall=a.recall,precision_083=a.precision_083,FPR=a.FPR))
    gs=gates[(gates.key=="F0_then_"+candidate("lgb"))&(gates.group=="enrolled")]
    checks=re.groupby("source").agg(n=("n","sum"),passed=("passed","sum"),largest_error=("max_error","max")).reset_index()
    bad=draws.query("group=='extra' and arm=='challenger'").groupby("family").sparse.apply(lambda z:(z>1).sum())
    out=["# PHASE-ZTF V10.3 | Coverage-specific classifiers and calibration",
        f"**{int(s.passed.sum())} of {len(s)} families passed the historical advancement screen.** Retain F0. The primary challenger changed later Ibc average precision by {delta('lgb'):+.4f} for LightGBM and {delta('extra'):+.4f} for Extra Trees. These are retrospective comparisons. [Decisions for the next release](ROADMAP.md) · [Design and reproducibility](README.md)",
        f"On the full enrolled sample, F0 followed by the blind LightGBM challenger found {int(l.TP)} of {int(l.Ibc)} Ibc and produced {int(l.FP)} false calls. The earlier V10.2 full LightGBM fallback found {int(v.TP)} with {int(v.FP)} false calls using archived metadata. The recall target here requires {need} true calls. The V10.3 branch remains {need-int(l.TP)} short.",
        "## 1. Does separate training improve Ibc ranking?",
        "The primary pooled model uses a shared temperature and cutoff. The challenger trains sparse and well-observed experts and uses partially pooled calibration and guarded local thresholds. Both use g/r summaries without host or redshift, identical class-by-coverage weights and identical parent folds. The lgb family is LightGBM and extra is Extra Trees.",
        "The original historical parents provide the primary comparison because the dated additions are enriched for positives. Original and dated rows overlap. All historical scores come from an outer fold excluded from every fitting role.",
        table(pick("history",["original","dated","original_sparse"])[cols]),
        "The later population was used in earlier research. The usable set is split into matched and extra according to F0 coverage. The well and sparse strata use light-curve coverage only.",
        table(pick("later",["usable","matched","extra","sparse","well"])[cols]),
        "AP denotes Ibc average precision. The low column is the maximum recall attainable at FPR ≤ 2% on those scores. Actual recall uses the frozen threshold. Precision_083 standardizes the Ibc prevalence to 8.3%. An em dash indicates an undefined value such as precision without any positive calls. A no-call rule still assigns Ia or II.",
        "### Paired uncertainty",
        "Challenger minus pooled, using 1,000 paired parent bootstraps. Intervals are unadjusted 95% percentiles conditional on fitted scores and decisions.",
        table(pr[["group","family","metric","delta","lower","upper"]]),
        "The following experiment also resamples calibration and cutoff parents in separate roles. It holds classifier fits fixed. The fraction up is the share of 200 paired draws with positive change.",
        table(ri.query("group=='usable' and metric in ['AP','recall','loss']")),
        "## 2. Which change explains the difference?",
        "Incremental changes on usable later cases. Positive AP and recall changes favour the second policy. Negative loss and ECE changes favour the second policy. Each contrast holds the other factors fixed. See the [full contrast definitions](results/effects.csv).",
        table(eff[["family","factor","AP","low","TP","FP","loss","ECE"]]),
        "Experts compares separate and pooled learners with the same temperature procedure and shared threshold rule. Partial given split changes calibration on the two experts. Cut given split partial changes only the threshold rule. The role origin comparison replaces the enriched calibration and cutoff population with original parents. Threshold-only changes leave rankings unchanged.",
        "### Population sensitivity in pooled models",
        "The secondary paired comparisons below isolate training composition. The original and expanded arms retain common class targets. Preserve also restores the original distribution across coverage groups within each class. Inspect the original-to-preserve contrast before interpreting an apparent recovery as progress.",
        table(pl.query("metric=='AP' and group in ['original','usable','extra']")[["group","family","before","after","delta","lower","upper"]]),
        "## 3. Why some routes made no Ibc calls",
        "These are the final historical threshold roles. A cutoff must satisfy both limits simultaneously. The maximum precision column considers all tied-score thresholds under the 2% FPR limit. A high precision based on one positive can still coincide with negligible recall.",
        table(ft),
        f"In 200 resamples of the calibration and cutoff roles, the blind sparse challenger had no qualifying cutoff {int(bad['lgb'])} times for LightGBM and {int(bad['extra'])} times for Extra Trees. These counts quantify dependence on the historical decision sample.",
        "The next table separates errors on extra later parents. The three missed columns give the highest probability among the three classes before the decision rule. The last column gives the descriptive maximum number of true positives at 2% FPR in this subset. No later threshold is installed.",
        table(rank.query("cohort=='later' and group=='extra'")[["family","view","arm","Ibc","TP","missed_top_Ibc","missed_top_II","missed_top_Ia","rank_TP_at_2pct"]]),
        "## 4. Input availability and year effects",
        "Only blind is the primary route. All other rows assume archived redshift when present. Full and mask can also encode historical host availability. Receipt times for those metadata were unverified. These contrasts cannot establish real-time reliability.",
        table(pd.DataFrame(rows)),
        table(pick("later",["usable_2025","usable_2026","extra_2025","extra_2026"])[["group","policy","Ibc","TP","FP","AP","low"]]),
        "## 5. F0-first diagnostic and release gate",
        "F0 remains unchanged where supported. Each row shows a fixed fallback on the remaining usable parents. The denominator includes abstentions. Cross-route scores can have different scales, so their combined ranking is a diagnostic.",
        table(pd.DataFrame(branches)),
        f"The blind LightGBM fallback with F0 met {int(gs.passed.sum())} of {len(gs)} numeric gates on the later enrolled sample. The historical model advancement criteria are shown separately.",
        table(gs[["metric","value","relation","limit","passed"]]),
        table(s),
        f"Independent qualified Ibc added by this study are 0 of {MINIMUM}. The original earliest label opening is {OPEN.isoformat()}. Verified input availability, independent replication and the paired loss upper bound versus V9.7 remain outstanding.",
        "## 6. Checks and limitations",
        f"The grid contains {len(read('arms'))} policies and {len(cf):,} outer and final decision fits. It used {sum(~fi.fallback)} classifier fits and {sum(fi.fallback)} pooled fallbacks where a specialist had too few training cases. Replay counts refer to model–object comparisons.",
        table(checks),
        "The study uses one archive, historical thresholds and overlapping training sets. The later outcomes were already known to the project. Input availability, selection effects and sparse class counts constrain generalization. Full pipeline retraining with repeated selection remains part of V10.5. See [the decision criteria](design.json), [all metrics](results/metrics.csv), [subtypes](results/subtypes.csv), [calibration bins](results/reliability.csv) and [integrity manifest](reproduction.json)."]
    (HERE/"REVIEW.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")
if __name__=="__main__":main()
