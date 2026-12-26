"""Build the retrospective review from saved tables. Stage plans are human-reviewed separately."""
from common102 import *
from prospective import GATES, MINIMUM, OPEN

def table(df):
    def fmt(z):
        if isinstance(z,float):return f"{z:.4f}" if np.isfinite(z) else "—"
        return str(z)
    rows=[df.columns,["---"]*len(df.columns),*df.itertuples(index=False,name=None)]
    return "\n".join("| "+" | ".join(map(fmt,r))+" |" for r in rows)
def read(k):return pd.read_csv(R/(k+".csv"))
def main():
    verify(R/"seal.json")
    info=read("arms")
    hist=read("history")
    later=read("metrics")
    compare=read("paired")
    screen=read("screen")
    refit=read("refit_summary")
    point=read("routing")
    gates=read("gates")
    supp=read("support")
    checks=read("checkpoint_checks")
    raw=read("replay")
    err=read("errors")
    intervals=read("intervals")
    branch="F0_then_lgb__full"
    extra=err[(err.group=="extra")&(err.key=="lgb__full")].iloc[0]
    base=point[(point.key=="F0")&(point.group=="enrolled")].iloc[0]
    route=point[(point.key==branch)&(point.group=="enrolled")].iloc[0]
    need=int(np.ceil(GATES["recall"][0]*route.Ibc))
    col=["key","group","supported","Ibc","TP","FP","recall","precision_083","AP","low","loss","balanced"]
    probes=["lgb__base","lgb__full","extra__base","extra__full"]
    sel=later[later.key.isin(probes)&later.group.isin(["usable","extra","matched"])][col].sort_values(["group","key"])
    full=compare[(compare.arm=="full")&((compare.group=="usable")|((compare.group=="extra")&(compare.cohort=="later")))]
    form=compare[(compare.metric=="AP")&((compare.group=="usable")|((compare.group=="extra")&(compare.cohort=="later")))].copy()
    form["slice"]=form.cohort+" "+form.group+" "+form.family
    ft=form.pivot(index="arm",columns="slice",values="delta").reset_index()
    ef=intervals.query("group=='extra' and key=='lgb__full' and metric=='precision'").iloc[0]
    rows=point[(point.group=="enrolled")&point.key.isin(["F0"]+["F0_then_"+k for k in probes])]
    use=hist.query("group=='usable' and arm in ['base','full']")
    gm=gates[(gates.key==branch)&(gates.group=="enrolled")]
    maxerr=max(checks.max_error.max(),raw.max_diff.max())
    entries=[]
    for group in ["usable","extra"]:
        for field in ["M_r","r_asym","change_0_15","late_break","r_first_light","host_gr"]:
            v=supp[(supp.group==group)&(supp.field==field)].set_index("cohort")
            entries.append(dict(group=group,field=field,historical=v.loc["history","fraction"],later=v.loc["later","fraction"],
                           measured_Ibc=v.loc["later","Ibc_measured"],total_Ibc=v.loc["later","Ibc"]))
    out=["# PHASE-ZTF V10.2 | Physics-guided feature screen",
        f"**Retrospective research only.** {int(screen.consistent.sum())} of {len(screen)} candidate additions cleared the consistency screen and {int(screen.strong.sum())} cleared its stronger uncertainty check. Keep F0 frozen. [Next decisions](ROADMAP.md) · [Measurement definitions and reproduction](README.md)",
        f"On {int(route.enrolled):,} eligible later parents, the exploratory F0 then LightGBM branch recovered {int(route.TP-base.TP)} additional Ibc with {int(route.FP-base.FP)} additional false calls. Its recall was {route.recall:.1%}. Reaching {GATES['recall'][0]:.0%} here would require {need} true calls, {need-int(route.TP)} more than this branch produced. If F0 remained fixed, {need-int(base.TP)} of {extra.Ibc} Ibc in the added coverage would need to be found. The branch is a diagnostic only.",
        "## 1. What the measurements added",
        f"{len(info)} arms compared the same dated training parents, folds, coverage weights and two learners. The control has {int(info.loc[info.key=='lgb__base','columns'].iloc[0])} inputs. The full model has {int(info.loc[info.key=='lgb__full','columns'].iloc[0])}. AP is Ibc average precision. The low column is the best tie-preserving recall achievable at a false positive rate of at most 2% on the indicated scores. Actual recall uses the historical cutoff. Precision_083 standardizes prevalence to 8.3%.",
        "### Historical out-of-fold rankings",
        "Raw scores keep the fitted temperature and decision threshold out of the primary comparison. Each parent is excluded from its fit. Fold construction and the historical population weights are fixed across comparisons.",
        table(use),
        "### Previously examined later sample",
        "The usable group contains eligible parents with the requisite detections. Matched is the portion already supported by F0. Extra is the complement within usable. Scores here use the historical temperature. The control is the V10.1 model that preserves class mass by coverage.",
        table(sel),
        "### Incremental AP by feature group",
        "For add rows, the effect is the single addition minus baseline. For drop rows, it is full minus the model without that group. Positive numbers favour including the group. Full, availability, values and scatter each compare to baseline. The extra learner label means Extra Trees. The extra population means outside F0 coverage.",
        table(ft),"The comparisons describe model response under correlated inputs. Extra Trees also changes its random feature subset as dimension changes. These effects do not identify unique physical causes. See [paired results](results/paired.csv) for low-FPR recall and intervals and [the decision table](results/screen.csv) for consistency checks.",
        "## 2. Stability of the full representation",
        "Fixed predictions, 1,000 stratified paired parent bootstraps. Intervals are marginal 95% percentiles. Several hypotheses were explored and no familywise guarantee applies.",
        table(full[["cohort","group","family","metric","delta","lower","upper"]]),
        "The following table varies both training and evaluation parents. Each comparison uses two final fits on the same training sample and seed. History uses out-of-bag parents. These are raw AP differences. They exclude uncertainty from recalibrating and selecting a cutoff. The fraction of positive changes describes this resampling experiment.",
        table(refit[refit.metric=="AP"][["cohort","group","family","draws","median","lower","upper","fraction_up"]]),
        "## 3. Which inputs survive sparse coverage",
        "Fractions refer to nominal support for the indicated measurement. The two counts concern the later Ibc subset. Neither a missing value nor its scatter is filled with a physical zero.",
        table(pd.DataFrame(entries)),
        "### Input challenges on usable later parents",
        "All perturbations use the same full models. Flips count changes in the Ibc decision. The two dust screens retain the same observed signal-to-noise and schedule. Removing redshift or a host can move a case outside the training distribution. These checks measure dependence on inputs, with no estimates of the frequency of such events.",
        table(read("sensitivity").query("group=='usable'")[["family","scenario","flips","delta_AP","delta_low","delta_loss"]]),
        "## 4. Implications for coverage and calibration",
        "F0 keeps priority wherever it provides a prediction. Each branch below uses a fixed model only on the remaining usable parents. No threshold is tuned on the later audit. This comparison was added for diagnosis after the feature screen. F0 and the supplementary scores may be on different probability scales.",
        table(rows[["key","enrolled","supported","Ibc","TP","FP","recall","precision","precision_083","FPR"]]),
        f"At the observed fallback decision, LightGBM found {extra.calls} of {extra.Ibc} Ibc. For {int(ef.n)} positive calls, the two-sided exact 95% interval for observed precision runs from {ef.lo:.1%} to {ef.hi:.1%}. It is conditional on this fixed rule and an independent binomial sampling assumption.",
        table(err.query("group=='extra'")[["key","Ibc","calls","predicted_Ia","predicted_II","below_cut_top_Ibc","below_cut_other_top","raw_AP","calibrated_AP"]]),
        f"Among missed events, {extra.below_cut_top_Ibc} already ranked Ibc first, while {extra.below_cut_other_top} ranked a different class first. Their decision errors warrant separate tests of ranking and calibration. A lower cutoff can also select lower-ranked cases and may increase false calls.",
        table(read("subtypes").query("group=='extra' and key=='lgb__full'")[["subtype","Ibc","called","as_Ia","as_II"]]),
        table(read("calibration").query("group in ['matched','extra'] and key in ['lgb__full','extra__full']")),
        "ECE uses 10 equal-width probability bins. The calibration table is descriptive. It cannot determine a new threshold. Type IIb retains the previous mapping to II.",
        "### Check by year",
        table(later[later.key.isin(probes)&later.group.isin(["extra_2025","extra_2026"])][["key","group","Ibc","TP","FP","AP","low"]]),
        "## 5. Qualification remains closed",
        f"F0 with the full LightGBM fallback satisfied {int(gm.passed.sum())} of {len(gm)} numerical gates on this retrospective enrolled sample. This is a planning comparison. Scores and losses condition on coverage. Recall and false positive rates include abstentions in their denominators.",
        table(gm[["metric","value","relation","limit","passed"]]),
        f"Independent qualified Ibc contributed by this retrospective study are 0 of {MINIMUM}. The original protocol permits opening no earlier than {OPEN.isoformat()}. The independent paired loss comparison to V9.7 remains unavailable. Redshift and host timestamps are unresolved. Later outcomes were used in earlier research, so this sample cannot qualify V11.",
        "## 6. Verification",
        f"Checked {len(checks)} stored checkpoints across {int(checks.rows.sum()):,} parent predictions. Raw replay passed {int(raw.passed.sum())} of {int(raw.n.sum())} comparisons with maximum probability discrepancy {maxerr:.3g}. Feature tests include synthetic rises, half widths, dimming, missing bands, long gaps and negative fluxes. The [artifact manifest](reproduction.json) links the saved study to the earlier releases."]
    (HERE/"REVIEW.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")
if __name__=="__main__":main()
