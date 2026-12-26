"""Write the study review from the locked decisions and the completed local tables."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
def read(k):return pd.read_csv(R/(k+".csv"),float_precision="round_trip")
def dev(k):return read("development/"+k)
def show(v):
    if pd.isna(v):return "—"
    if isinstance(v,str):return v
    if isinstance(v,bool):return "yes" if v else "no"
    if abs(v)<.00005:return "0"
    if v==int(v):return f"{int(v):,}"
    return f"{v:.4f}"
def table(headers,rows):
    def line(items):return "| "+" | ".join(show(x) for x in items)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(row) for row in rows)])
def main():
    choice=json.loads((R/"development"/"selection.json").read_text())
    assert choice["qualified"] is False
    assert choice["advance"] is False, "A different development decision requires a fresh interpretation"
    diagnostic=choice["diagnostic"]
    selections=dev("selection")
    boot=selections.query("role=='boot'")
    outer=selections.query("role=='outer'")
    cells=read("cell_counts");effects=read("feature_inference");seeds=read("seed_checks")
    counts=read("coverage_ledger");ledger=read("training_ledger")
    fit=dev("confirmation_fits")
    total=ledger.new_fits.sum()+256+fit.new_fits.sum()
    envelope=read("gate_envelope").query("group=='no_rejection'")
    budget=read("budget_envelope").query("family=='both' and arch=='all'").iloc[0]
    limit=read("frontier")
    tr=read("threshold_support")
    rt=read("retention")
    common=rt.query("group=='common_original'").set_index("strategy")
    devs=rt.query("group=='original'").set_index("strategy")
    eligible=devs.loc["diagnostic"]
    candidate=devs.loc["full_coverage_only"]
    report=[]
    add=report.append
    add(f"""# PHASE-ZTF V10.5 | Which changes help Ibc classification?

16 December 2026 · [Decision record](ROADMAP.md) · [Reproduction](README.md) · [Protocol](design.json) · [Selection](results/development/selection.json) · [Readiness ledger](results/readiness.json)

**No architecture advances. V11 remains closed.** Of {choice['full_budget_policies']:,} full-size g/r policies, {choice['numeric_eligible']} passed all historical numeric and coverage requirements. A qualifying option appeared in {choice['inner_eligible_folds']} of five inner rotations and {(boot.n_eligible>0).sum()} of 25 refitted selections. The refitted selections used {boot.policy_id.nunique()} different diagnostic policies. No new independent Ibc were evaluated.

**The largest changes came from the learner and the training population.** LightGBM and preserved coverage weights gave the strongest average rankings in their respective comparisons. The flat classifier led on average precision, while the direct Ibc classifier produced the most detections under the two operating limits. Each finding concerns a different endpoint. Avoid treating their combination as a validated model.

## Is threshold tuning enough?

Among 576 full-coverage policies, {int(budget.eligible_precision_FPR)} reached the 70% standardized precision and 4% false-positive limits together. At most {int(budget.max_calls)} of 191 Ibc were detected under both limits. The 60% recall target requires 115. Each row below reports the best observed value for one metric, so the values cannot be combined into a single model.""")
    add(table(["Gate","Required","Best","Policies passing","Undefined"],[
        [z.metric,z.relation+" "+str(z.target),z.best,z.passes,z.undefined] for z in envelope.itertuples()]))
    add("""As an exploratory check, give a cutoff search the true historical answers. For each of 288 fitted ranking specifications, retain ties and either use one threshold everywhere or allow a different one for every outer fold and coverage group. A dynamic program allocates the false-positive budget across these groups. Hard routes keep the first-stage gate. Counts are the highest true positives per column across these fixed rankings. These optimistic values cannot be used as predictions or operating thresholds.""")
    add(table(["Cutoff freedom","TP at 2% FPR","TP at 4% FPR","TP with 4% FPR and 70% precision","Recall under both"],
              [[k,m.TP_02.max(),m.TP_04.max(),m.TP_both.max(),m.recall.max()] for k,m in limit.groupby("scope")]))
    add(f"""Across {len(tr):,} threshold records from five outer folds, {tr.infeasible.sum():,} allowed no positive calls, {tr.few.sum():,} were supported by just one to four true positives, and {tr.borrow.sum():,} borrowed a pooled threshold. Records count both coverage branches for local rules. Shared and borrowed decisions can repeat. The optimistic search bounds these ranking and threshold forms on these observations only.

[Gate limits](results/gate_envelope.csv) · [Architecture limits](results/budget_envelope.csv) · [Cutoff search](results/frontier.csv) · [Threshold support](results/threshold_support.csv)

## What changed on unseen historical parents?

The nested procedure selects inside each rotation and pools the five untouched outer folds. The control uses the same learner family with a pooled, coverage-preserved flat classifier. The last two rows are historical sensitivity checks. Removing rejection holds the choices fixed. Restricting selection to full coverage ranks again inside each fold.""")
    order={"control":"Paired control","diagnostic":"Nested diagnostic","same_without_rejection":"Disable rejection","full_coverage_only":"Select within full coverage"}
    add(table(["Procedure","Retained","Ibc kept","TP","FP","Recall","Precision¹","AP","Low²","F1","Loss","Balanced"],
              [[v]+[devs.loc[k,c] for c in ["supported","supported_Ibc","TP","FP","recall","precision_083","AP","low","macro_F1","loss","balanced"]] for k,v in order.items()]))
    add(f"""¹ Precision standardized to 8.3% prevalence. ² Maximum recall at 2% FPR on the retained probability ranking. F1 is macro F1. Losses and AP use scored cases. TP, FP, actual recall and F1 use all 4,469 original parents, including 191 Ibc. A blank precision indicates zero positive calls.

The nested diagnostic rejected {int(eligible.enrolled-eligible.supported)} parents including {int(eligible.Ibc-eligible.supported_Ibc)} Ibc. On the identical {int(eligible.supported):,} retained parents, AP was {common.loc['diagnostic','AP']:.4f} versus {common.loc['control','AP']:.4f} for the control. Both had low-FPR recall of {common.loc['control','low']:.4f}. The apparent increase in low-FPR recall over the unrestricted control disappears on the same parents. Of all 191 Ibc, {int(eligible.miss_to_Ia)} went to Ia and {int(eligible.miss_to_II)} to II. Disabling rejection recovered {int(devs.loc['same_without_rejection','TP']-eligible.TP)} more Ibc with {int(devs.loc['same_without_rejection','FP']-eligible.FP)} more false positives. Full-coverage selection still misses the target by {int(115-candidate.TP)} Ibc.

### Uncertainty in the comparison

Differences below subtract the paired control. The fixed-score intervals use 1,000 paired parent draws conditional on the fitted predictions. Each arm retains its own support. A separate set of 25 refits changes the training sample, seed, calibration, cutoff, selection and held-out parents. The refit ranges describe single rotations and have limited precision. They cannot serve as confidence intervals for a five-fold average.""")
    a=dev("nested_intervals").query("group=='original'").set_index("metric")
    b=dev("refit_ranges").set_index("metric")
    add(table(["Metric","Change","Fixed lower","Fixed upper","Refit median","Refit 2.5%","Refit 97.5%"],
         [[m,a.loc[m,"delta"],a.loc[m,"lower"],a.loc[m,"upper"],b.loc[m,"median"],b.loc[m,"lower"],b.loc[m,"upper"]]
          for m in ["AP","recall","low","FPR","loss","balanced","ECE","coverage"]]))
    failed=", ".join(k for k,v in choice["paired"].items() if not v)
    add(f"""Failed paired requirements include {failed}. The five outer diagnostic IDs were {', '.join(map(str,outer.policy_id))}. The separate historical ranking over all out-of-fold forecasts saved policy {choice['diagnostic_id']} for a retrospective stress test.

**{diagnostic.replace('__',' · ')}**

This single policy saw the historical rankings during selection. The nested metrics describe the selection procedure. This diagnostic has no prospective performance estimate.

[Outer and resampled choices](results/development/selection.csv) · [Retention](results/retention.csv) · [Misses](results/errors.csv) · [Choice stability](results/stability.csv) · [All fixed policies](results/development/full_grid.csv)

## Which factors mattered on a common population?

These marginal means average over the other factors in the 576 full-coverage g/r policies on the 4,469 original parents. Equal cell weights include repeated parameter values. The range between the highest and lowest means describes sensitivity within this design. It does not establish a causal improvement outside the study.""")
    margin=read("comparable_margins").query("group=='original'")
    ranges=[]
    for field,g in margin.groupby("factor"):
        top=g.loc[g.AP.idxmax()];bottom=g.loc[g.AP.idxmin()]
        if abs(top.AP-bottom.AP)<1.e-12:bottom=g.iloc[-1]
        peak=g.loc[g.recall.idxmax()]
        ranges.append([field,top.level,top.AP,bottom.level,bottom.AP,top.AP-bottom.AP,peak.level,peak.recall,peak.FPR])
    add(table(["Factor","Top AP level","AP","Lowest AP level","AP","AP range","Top recall level","Recall","FPR"],
              sorted(ranges,key=lambda v:-v[5])))
    variance=read("variance_shares")
    pool=variance.query("mode=='pooled'")
    repeat=variance.query("mode=='boot' and order==1")
    add("""### Share of variation across the 576 policies

This secondary decomposition measures how much the metrics vary as the seven design factors change. It divides the variance of each metric across the balanced grid into seven main effects and all 120 interactions. Each term measures variation beyond all its lower-order terms. Values below are percentages of the metric variance across policies. They are not percentages of events explained or gains over the control. The last two columns count refits in which a factor had the largest main effect. Refits can share historical cases.""")
    contributions=[]
    for t in pool.query("order==1").itertuples():
        freq=[]
        for m in ["AP","recall"]:
            winners=repeat.loc[repeat.groupby("rep")[m].idxmax().dropna()]
            freq.append((winners.term==t.term).sum())
        contributions.append([t.term,100*t.AP,100*t.low,100*t.recall,100*t.balanced,*freq])
    others=pool[pool.order>1]
    add(table(["Factor","AP %","Low %","Recall %","Balanced loss %","Top AP of 25","Top recall of 25"],
        sorted(contributions,key=lambda t:-t[1])+[["All interactions"]+list(100*others[["AP","low","recall","balanced"]].sum())+["—","—"]]))
    add(table(["Metric","Largest interaction","Share %"],[
        [m,others.loc[others[m].idxmax(),"term"],others[m].max()*100] for m in ["AP","low","recall","balanced"]]))
    add("[All variance components](results/variance_shares.csv) · [Signed effects by rotation and refit](results/variation_contrasts.csv)")
    add("""Flat, probabilistic, hard and direct architectures use the same denominator. Soft and hard share probability rankings but have different decisions. Cutoff changes alone leave AP unchanged. Examine recall and false positives together.""")
    add(table(["Architecture","AP","Low","Recall","FPR","F1","Loss","Balanced","ECE"],
        [[v.level,v.AP,v.low,v.recall,v.FPR,v.macro_F1,v.loss,v.balanced,v.ECE] for v in margin.query("factor=='arch'").itertuples()]))
    stage=read("stage_intervals").query("population=='preserve' and route=='pool'")
    miss=read("stage_misses").query("group=='original'").merge(read("policies"),left_on="policy_id",right_on="id")
    miss=miss.query("population=='preserve' and route=='pool' and cal=='stage' and source=='dated'")
    miss=miss.groupby("family")[["Ibc","first_miss","second_miss","both_high"]].sum()
    add("""In the compact metadata screen, the largest AP interactions involved entropy rejection with stage calibration (+0.0823) and with the learner family (−0.0803 for Extra Trees relative to LightGBM). Those comparisons change the retained sample. In the full-size g/r grid, changing the population from unrestricted expansion to coverage preservation raised average AP from 0.2650 to 0.3213. Keeping all inputs blind, pooling the two coverage groups gave 0.3040 versus 0.2921 for separate branches. The ranking effects differ across the two experiments, which also differ in model capacity and test design.""")
    add("""### Which hierarchical stage accounts for the difference?

Start from the implied flat factors, calibrate both binary stages separately and average each substitution's effect across the two possible orders. The sum of the stage contributions gives the change from flat to soft. The interaction column is the difference of differences. The last three columns partition all actual original Ibc at a diagnostic boundary of 0.5 for each stage. The operating threshold can differ.""")
    parts=[]
    for fam,g in stage.groupby("family"):
        s=g.set_index("term")
        v=miss.loc[fam]
        assert v.Ibc==191 and v.first_miss+v.second_miss+v.both_high==191
        parts.append([fam,s.loc["cc","effect"],s.loc["within","effect"],s.loc["interaction","effect"],s.loc["total","effect"],
                      s.loc["total","lower"],s.loc["total","upper"],v.first_miss,v.second_miss,v.both_high])
    add(table(["Family","Core collapse","Ibc given collapse","Interaction","Total AP change","Lower","Upper","First miss","Second miss","Both high"],parts))
    add("""Intervals are exploratory paired 95% bootstrap estimates with fixed scores. Neither family shows a reliable improvement from the combined substitution.

[Common-population means](results/comparable_margins.csv) · [All retention policies](results/blind_margins.csv) · [Stage intervals](results/stage_intervals.csv) · [Stage errors](results/stage_misses.csv) · [All stage substitutions](results/stage_swaps.csv.gz)

## Physical features and their interactions""")
    add(f"""The compact historical holdout includes {effects.n.iloc[0]} original parents and {effects.Ibc.iloc[0]} Ibc with recorded redshift. Each contrast averages the paired AP change across the other feature subsets in a fixed pooled, coverage-preserved flat model. Across the 56 main and two-way contrasts for both learners, {effects.clears.sum()} passed the multiplicity-adjusted 5% test. The reported bounds are simultaneous. The seed range repeats the LightGBM anchor three times in total.""")
    mainfx=effects.query("contrast=='main'")
    feats=[]
    for s in seeds.query("contrast=='main'").itertuples():
        z=mainfx[mainfx["first"]==s.first].set_index("family")
        feats.append([s.first]+[z.loc[f,m] for f in ["lgb","extra"] for m in ["delta","simultaneous_lower","simultaneous_upper"]]+[min(s.seed0,s.seed1,s.seed2),max(s.seed0,s.seed1,s.seed2)])
    add(table(["Group","LGB ΔAP","Lower","Upper","Extra ΔAP","Lower","Upper","LGB seed min","LGB seed max"],feats))
    inter=effects.query("contrast=='interaction'")
    pairs=inter.loc[inter.delta.abs().nlargest(4).index]
    add("The four largest absolute two-way AP effects in these anchors are shown below. Ordering by magnitude favors chance extremes.")
    add(table(["Family","First","Second","ΔΔAP","Lower","Upper","Adjusted p"],
        [[z.family,z.first,z.second,z.delta,z.simultaneous_lower,z.simultaneous_upper,z.adjusted_p] for z in pairs.itertuples()]))
    anchor=read("anchors").query("group=='original'")
    add("The two metadata controls below isolate availability and scatter additions to the gr+z base. The blind control can have a different denominator. Each row uses compact learners on one fold.")
    add(table(["Mask","Family","Parents","Ibc","AP","Low","TP","FP"],
         [[{0:"Base",127:"All seven",128:"Availability",129:"Scatter",130:"Blind"}[z.mask],z.family,z.enrolled,z.Ibc,z.AP,z.low,z.TP,z.FP]
         for z in anchor[anchor["mask"].isin([0,127,128,129,130])].itertuples()]))
    add(f"""**Scope of the screen.** All 128 feature combinations and three controls were retrained at reduced capacity. The {int(cells.evaluated.sum()):,} scored cells include {int(cells.redundant.sum()):,} exact parameter duplicates, leaving {int(cells.parameter_distinct.sum()):,} distinct specifications under the recorded definition. {int(cells.no_positive_cutoff.sum()):,} had no usable positive cutoff for either coverage group. {int(cells.no_call_on_original.sum()):,} made zero positive calls on the original holdout. {int(counts.meets_numeric_and_coverage.sum())} cleared the numerical and coverage screen there. This archive experiment cannot establish timely access to metadata.

There were {int(total):,} new component fits, counting {int(ledger.new_fits.sum()):,} across the screen, five rotations and 25 refits, 256 additional anchor fits and {int(fit.new_fits.sum())} full-history and out-of-fold confirmation fits. Reused predictors and alternate decision rules do not add fits.

[Adjusted contrasts](results/feature_inference.csv) · [Seed effects](results/seed_checks.csv) · [Exploratory factorial averages and interactions](results/factor_effects.csv) · [All cells](results/compact_grid.csv.gz) · [Equivalence counts](results/cell_counts.csv)
""")
    later=read("later")
    enrolled=later.query("group=='enrolled'").set_index("key")
    key="V105_"+diagnostic
    joined="F0_then_"+key
    keys={"F0":"F0","V10":"V10","V101_lgb__dated__gr":"V10.1 dated","F0_then_V102_lgb__full":"F0 + V10.2 full",
          "V103_lgb_pool":"V10.3 pooled","V103_lgb_split":"V10.3 split","V104_lgb_blind_soft":"V10.4 soft",
          "F0_then_V104_lgb_blind_soft":"F0 + V10.4 soft",key:"V10.5 diagnostic",joined:"F0 + V10.5"}
    add("""## Post-freeze stress test on the previously inspected archive

There were 2,063 later parents. The three-class endpoint includes 2,005 with 116 Ibc. Of these, 1,953 with 114 Ibc have usable g/r. Only 1,192 with 53 Ibc are on F0 support. F0-first policies preserve all decisions on that set. Full enrolled recall would require 70 Ibc detections. Earlier version examples below use LightGBM for V10.1 through V10.4. Differences in scored populations affect AP and the number of gates met.""")
    add(table(["Policy","Scored","Ibc scored","TP","FP","Recall","Precision¹","AP","Low","F1","Balanced","Gates"],
          [[v]+[enrolled.loc[k,c] for c in ["supported","supported_Ibc","TP","FP","recall","precision_083","AP","low","macro_F1","balanced","gates"]] for k,v in keys.items()]))
    later_one=enrolled.loc[key]
    joined_one=enrolled.loc[joined]
    add(f"""Among 61 usable Ibc outside F0 support, the diagnostic retained 26 and identified none. The V10.2 full fallback previously identified four, using metadata with unverified receipt times. With F0 first, the diagnostic needs {max(0,70-int(joined_one.TP))} additional true detections to reach the recall target. The standalone diagnostic misses {int(later_one.miss_to_Ia)} Ibc as Ia, {int(later_one.miss_to_II)} as II and {int(later_one.miss_abstain)} through abstention. The table below compares the same scored parents in each pair. Every change subtracts the reference from the diagnostic.""")
    matched=read("common_support")
    sel=matched[matched.comparison==key]
    add(table(["Reference","Population","Parents","Ibc","ΔAP","ΔLow","ΔRecall","ΔLoss","ΔBalanced"],
       [[keys[z.reference],z.group,z.n,z.Ibc,z.change_AP,z.change_low,z.change_recall,z.change_loss,z.change_balanced]
        for z in sel.itertuples() if z.reference in ("F0","V103_lgb_pool","V104_lgb_blind_soft") and z.group in ("matched","extra")]))
    noise=read("flux_stability")
    add("The perturbation experiment used all 2,010 usable unlabelled light curves, including 57 outside the supervised endpoint. In 24 matched perturbations to the observed fluxes, the following fractions describe changes across parent and draw pairs. This experiment holds coverage and cadence fixed. It does not capture systematic errors in dust, distance, host association or acquisition.")
    add(table(["Population","Parents","Mean Ibc probability SD","Decision change","Ibc call change","Abstention change"],
           [[z.group,z.n,z.mean_sd,z.any_decision_change,z.positive_flip,z.abstain_flip] for z in noise[noise.policy==diagnostic].itertuples()]))
    replay=dev("replay")
    assert (replay.passed==replay.n).all()
    add(f"""[Later archive](results/later.csv) · [Identical support](results/common_support.csv) · [Gate checks](results/later_gates.csv) · [Subtype counts](results/subtypes.csv) · [Flux stress](results/flux_stability.csv)

## Reproducibility and decision

All {int(replay.n.sum()):,} saved prediction comparisons passed across the raw-input sample and full checkpoint replay, covering {replay.key.nunique()} policies. These are repeated computational checks, without additional independent events. Each of 14 policies was checked on 26 raw-input cases and 2,063 stored feature sets. The maximum absolute probability error was {replay.max_error.max():.3g}.

Retain F0 and the earlier locked controls. Return first to representative, date-verified rare-class data and usable observations. The [roadmap](ROADMAP.md) assigns the evidence and remaining corrections to each version. No retrospective comparison supplies prospective qualification credit.""")
    (ROOT/"REVIEW.md").write_text("\n\n".join(report).strip()+"\n",encoding="utf-8",newline="\n")
    print("Review generated for",diagnostic,"with",total,"new fits")
if __name__=="__main__":main()
