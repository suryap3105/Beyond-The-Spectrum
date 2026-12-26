"""R0 uses saved diagnostic tables and the original protocol texts only."""
from core import *

def plot(out,ap,bridge,groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"ytick.major.size":0,"text.color":"#17324a","axes.labelcolor":"#17324a"})
    fig,axes=plt.subplots(2,1,figsize=(9.3,5.9),sharex=True)
    fig.subplots_adjust(left=.35,right=.95,bottom=.2,top=.80,hspace=.55)
    fig.text(.025,.93,"OANet 0.8    /    Where the development AP gain comes from",fontsize=15,weight="bold")
    fig.text(.026,.865,"Augmented minus standard Villar–LightGBM    •    2020–23 rolling predictions    •    95% parent bootstrap intervals",fontsize=10)
    gains=ap[ap.arm.eq("gain")].set_index("scope")
    g=groups[(groups.scope=="full")&(groups.group=="unmatched_exact")].copy()
    g.index=g.level.astype(str)
    sets=[[(gains.loc["full"],"All development"),(gains.loc["matched"],"After eligibility screening"),
           (bridge.loc["matched_minus_full"],"Change after screening")],
          [(g.loc["False"],"Excluded objects"),(g.loc["True"],"Eligible objects")]]
    for i,(ax,items) in enumerate(zip(axes,sets)):
        ax.set_title(["Paired difference in average precision","Contributions to the full development difference"][i],loc="left",fontsize=11,weight="bold")
        for j,(r,label) in enumerate(items):
            col="#08776D" if r.low>0 else "#515D86"
            n,k=(r.N,r.Ibc) if i==0 else (r.parents,r.positives)
            count=f"{int(n):,} parents, {int(k)} Ibc"
            if label.startswith("Change"):count="same parent draws"
            ax.errorbar(r.value,j,xerr=np.array([[r.value-r.low],[r.high-r.value]]),fmt="o",color=col,capsize=3,lw=1.6)
            ax.text(r.high+.006,j,f"{r.value:+.4f}",va="center",fontsize=9,color=col)
            ax.text(-.025,j,label+"   ("+count+")",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=8.6)
        ax.axvline(0,color="#273E51",ls="--",lw=1)
        ax.set(xlim=(-.13,.14),ylim=(len(items)-.5,-.5),yticks=[])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="x",alpha=.25)
    fig.text(.025,.08,"The bottom panel keeps the original precision ranks and the full positive denominator. Its two estimates add to the full gain.",fontsize=9)
    fig.text(.025,.035,"The interval for the change includes zero. Screening changes the sample and the ranks. No causal effect is identified.",fontsize=9)
    fig.savefig(out/"AP_diagnostic.pdf",metadata={"Author":"Surya","CreationDate":None,"ModDate":None})
    fig.savefig(out/"AP_diagnostic.png",dpi=135)
    plt.close(fig)

def report(out):
    ap=read(out,"AP")
    gain=ap[ap.arm.eq("gain")].set_index("scope")
    bridge=read(out,"AP_bridge").set_index("term")
    groups=read(out,"group_contributions")
    plot(out,ap,bridge,groups)
    full="primary_2020_23"; match="matched_2020_23"
    counts=read(out,"fit_support")
    d=counts[(counts.scope==full)&counts.family.eq("all")].iloc[0]
    g=counts[(counts.scope==match)&counts.family.eq("all")].iloc[0]
    failure=read(out,"fit_failures")
    wide=failure.pivot(index=["scope","family","N","Ibc"],columns="band",values="failure_rate").reset_index()
    def fit_table(levels):
        return md(wide[wide.scope.isin(levels)].rename(columns={"N":"Parents","g":"g failures","r":"r failures"}))
    ties=read(out,"tie_summary")
    tv=ties[ties.score.eq("final_raw")&ties.scope.isin([full,match])]
    tv=tv[["scope","support","N","Ibc","blocks","largest","tied_Ibc","mass_share"]]
    tc=ties[(ties.score=="final_raw")&ties.support.eq("neither")&ties.scope.isin(map(str,C["years"]))]
    blocks=read(out,"tie_blocks")
    peak=blocks[(blocks.score=="final_raw")&blocks.scope.eq(full)&blocks.support.eq("all")].sort_values("size",ascending=False).iloc[0]
    bound=read(out,"prior_boundary").set_index("relation")
    b=bound.loc["equal"]; h=bound.loc["above"]
    prior=read(out,"prior_members")
    note=prior[prior.relation.eq("equal")].groupby(["g_status","r_status"]).y.agg(["size","sum"]).reset_index().rename(columns={"size":"Parents","sum":"Ibc"})
    src=read(out,"registry_by_year")
    ctrl=src[(src.family=="controls")&src.broker.eq("all")&src.rule.eq("matched")].set_index("scope")
    q=ctrl.loc[full];tim=read(out,"control_time").iloc[0]
    reasons=read(out,"screen_exclusions")
    excluded=reasons[reasons.scope.eq(full)&reasons.family.eq("controls")].set_index("reason")
    annual=ctrl.loc[[str(i) for i in C["years"]],["N","Ibc","exposure","recruitment","other_only"]].reset_index()
    selected=src[src.scope.eq(full)&src.family.isin(["Ia","II"])&src.broker.eq("all")&src.rule.eq("matched")]
    cont=groups[groups.group.eq("unmatched_exact")&groups.scope.eq("full")]
    keep=cont[cont.level.eq("True")].iloc[0];drop=cont[cont.level.eq("False")].iloc[0]
    drivers=read(out,"driver_examples")
    examples=drivers[(drivers.scope=="full")&drivers.direction.eq("positive")].copy()
    examples["term and 95% interval"]=[ci(r.value,r.low,r.high,5) for r in examples.itertuples()]
    leverage=read(out,"full_leverage").iloc[0]
    change=bridge.loc["matched_minus_full"]
    first=examples.iloc[0]
    table=bridge.loc[["removed_positive_mass","renormalization","ranking_change","matched_minus_full"],["summary","valid"]].copy()
    table.index=["Remove excluded Ibc contributions","Change positive denominator","Recompute ranks","Net change"]
    table.index.name="Accounting step"
    old=read(out,"prior_members")
    m20=read(out,"model_contract")
    ncols=int(m20.fields.iloc[0])
    prev=read(out,"grid_history")
    grid=prev[prev.arm.isin(["villar","fixed_phase","dropout","two_stage"])&~prev.diagnostic]
    ratio=rate(int(b.few_both),int(b["size"]))
    year19=ties[ties.scope.eq("2019")&ties.score.eq("final_raw")&ties.support.eq("all")].iloc[0]
    a=ap.pivot(index=["scope","N","Ibc"],columns="arm",values="summary").reset_index()
    write(out/"R0_report.md",f"""# OANet 0.8 · R0 development diagnosis

Surya · Development evidence through c0f8660 · G7 closed

**The current evidence favors a paper on temporal drift, selection effects and reliability.** A large part of the average precision (AP) gain comes from Ibc that would fail the historical-use screen. The matched estimate is inconclusive. The difference between the two gains is itself uncertain. The same selection predicate permits registry hits in both periods. Development coverage changes with time, but these data cannot identify the cause of the reported later pattern. Failed band fits also create a single score for many distinct objects.

**Recommendation.** Proceed only to Step 1 to fix the evaluation target. There is no basis here for spending the single G7 evaluation or claiming improved transfer. No new classifier, budget, threshold or prediction was tried.

| Development population | Parents | Ibc | Augmented minus baseline AP with 95% CI |
| --- | --- | --- | --- |
| Original rolling sample | {d.N} | {d.Ibc} | {gain.loc['full','summary']} |
| Same eligibility predicate as the locked design | {g.N} | {g.Ibc} | {gain.loc['matched','summary']} |

![AP differences and contributions](AP_diagnostic.png)

## 1. Study goal

This follow-up asks why a previously reported gain changes under screening. It is exploratory because the aggregate results and the large boundary tie were already known. The [diagnostic amendment](../../preregistration/2026-12-20_R0_diagnostics.md) fixed the analyses before execution. The headings follow the [REFORMS reporting framework](https://doi.org/10.1126/sciadv.adk3452). The decision concerns a retrospective study of cataloged, peak-covered ZTF transients. The records do not establish prospective or real-time performance.

## 2. Computational reproducibility

Use the pinned [environment](../../requirements.txt), [diagnostic configuration](../../configs/R0_diagnostics.json) and [input hashes](inputs.csv). Run `./.venv/Scripts/python.exe -B -X utf8 R0/run.py --replay` in the project root. The command creates a new temporary output directory. [Execution record](RUNLOG.jsonl) · [Numerical checks](checks.csv). Old artifacts remain intact. Matching computations cannot establish valid labels or independent observations.

## 3. Data quality and control selection

The unit is one unique parent. Ibc includes Ib, Ic, Ic-BL and Ib/c. Controls are the Ia and II families including IIb in II. [The original selection](../../src/protocol.py) keeps exact archived TNS agreements in the full earlier cohort. For the matched analysis, the [shared eligibility rule](../../src/exposure.py) additionally excludes earlier role, acquisition or roster matches and unresolved proximity hits. A registry-only identity remains eligible. The strict rule also removes registry hits. The historical role flags include more than known model training.

Of {excluded.N.iloc[0]} full development controls, {excluded.loc["role_only","parents"]} had a prior role alone, {excluded.loc["proximity_only","parents"]} had proximity ambiguity alone, and {excluded.loc["both","parents"]} had both. The matched pool retained {excluded.loc["matched","share"]}. Its registry share was {q.exposure}. Of the flagged controls, {int(q.recruitment)} carried the earlier recruitment flag and {int(q.other_only)} were captured only by other registry components. None carried the retained backfill flag. Other components were saved as a union, so their exact origin cannot be recovered from these data. These flags are never model features.

{md(annual)}

{md(selected[["family","N","Ibc","exposure"]])}

**Diagnosis.** The full and matched rules differ by design. The matched rule and the recorded G3 rule agree for every development parent. The same pre-partition code forms the registry union for all years. The calendar branch chooses the partition. There is no control-specific veto or separate registry implementation in that code. A check of the expected census at lock creation is an assertion, not an additional eligibility filter.

Among matched controls, exposure changed from {tim.early} in 2020–21 to {tim.recent} in 2022–23. The later minus earlier difference was {tim.recent_minus_early}, using {tim.N} controls and {tim.Ibc} Ibc. Changing registry coverage or population mix over time is plausible. The development trend alone cannot distinguish those mechanisms, explain a later absence, or establish a label-quality difference. The [lock receipt](../../preregistration/FINAL_LOCK.json) contains no control-by-registry breakdown. The control count mentioned in the request was not independently verified or used in a calculation.

[Control flags](control_flags.csv) · [Disjoint exclusions](screen_exclusions.csv) · [Families, brokers and periods](registry_by_year.csv) · [Time contrast](control_time.csv).

## 4. Preprocessing, missingness and tied scores

[Band fitting](../../src/villar.py) requires seven distinct epochs. A band can also fail convergence or the physical checks. In the retained feature set a failed band has seven missing fit values and a success indicator of zero. If either band fails, all three colors are missing. With both failures the {ncols} predictors reduce to two zeros and {ncols-2} missing values. The inputs lack a feature that distinguishes different failure reasons. The [tree configuration](model_contract.csv) enables native missing handling, with zero treated as a value. Splits follow the learned missing branch. There is no parameter imputation or special per-object fallback. A class-degenerate training-stage prior is a separate safeguard. The [feature audit](feature_audit.csv) verifies these values in the stored development rows.

**Yearly failure rates.** Entries give failures over parents and Wilson 95% intervals. The training-only 2018 sample and diagnostic 2019 sample never enter the primary estimates. Within a class, the Ibc column is the number belonging to the endpoint.

{fit_table(["2018","2019"])}

{fit_table([str(i) for i in C["years"]])}

{fit_table([full,match])}

[Failure reasons and band denominators](fit_failures.csv) · [Number of successful bands](fit_support.csv). Fit-failure rates for the sealed population are **unknown**. Its receipt contains no fit-status fields.

**Exact ties.** A block contains at least two equal scores at stored precision. The table groups the original raw augmented scores within each support category and in all parents. The separate [size histogram](tie_histogram.csv), [every block](tie_blocks.csv), [members](tie_members.csv) and [all yearly summaries](tie_summary.csv) include the raw baseline and the calibrated output. Counts from different models or overlapping scopes cannot be added. The ECE/Platt calculation did not select the ranking model.

{md(tv)}

In the original pool, the largest block had {int(peak['size'])} parents, {int(peak.positives)} Ibc and {int(peak.both)} successful two-band fits. Tree leaves can collapse distinct inputs onto one score. Missing fits explain only some ties. For neither-band successes there was one block per year, with sizes {', '.join(str(i) for i in tc.largest)} in calendar order. For 2019 separately, {int(year19.N)} parents including {int(year19.Ibc)} Ibc formed {int(year19.blocks)} tied groups. No 2019 validation score enters a selection or cutoff.

**Why 0.098398 is a tie.** The last eligible 2023 subset under the 60-day embargo contained {int(b.N)} parents and {int(b.Ibc)} Ibc. There were {int(h['size'])} parents and {int(h.positives)} Ibc strictly above the old candidate's revised boundary. The required positive at rank {(int(b.Ibc)+1)//2} lies in a block of {b.share} at the same raw score {b.raw_boundary!s}. The block contains {b.Ibc_share} Ibc, fewer than five positives. All its members have the same input vector. Both bands fell below the distinct-epoch minimum for {ratio} of those parents.

{md(note)}

The proposal's fixed Platt map sends the raw block to {b.probability_boundary!s}. The existing inclusive rule takes the whole block. Rounding the displayed number and reapplying it could change membership. The OOF probability stored for validating 2023 used an earlier map. The proposed map was derived afterward from that year's eligible scores. These are construction facts, not an evaluation of the proposed threshold. [Boundary counts](prior_boundary.csv) · [Parent identities](prior_members.csv).

## 5. Modeling decisions and paths considered

The [paper supplement](development_paths.md) records tried, rejected and skipped branches and their dates and commits. The [LaTeX version](development_paths.tex) is ready for inclusion when the manuscript resumes. The [grid record](grid_history.csv) lists {len(grid)} rolling tree settings across the primary years, including repeated settings across years and variants. It includes diagnostic rows separately. [Features](rolling_inputs.csv) · [Thresholds](threshold_history.csv) · [Full chronology](decision_history.csv). Frozen H/B decisions and V11 did not change. No new proposal entered this analysis.

## 6. Leakage safeguards

The audit used only the fixed development partition, its derived files, relevant code and the permitted receipt. Predictions were joined one to one by parent and checked against the original arm caches. Registry, role, subtype and year are diagnostic groupings only. Parent-wise resampling keeps both model scores together. The [earlier split audit](../../results/protocol_audit.md) documents the time embargo. Peak year is a proxy for chronology. Actual classification times, physical template overlap and calibration dependence are unresolved.

## 7. Metrics, attribution and uncertainty

AP is the mean of the precisions at the score levels of the true positives, including all ties at each level. Each Ibc therefore adds the change in its precision divided by the population's positive count. The scores are frozen. Contributions use full ranks until the last step. A control can affect many such precisions even though it has no positive contribution term of its own.

{md(a)}

**What accounts for the observed change?** The {int(drop.positives)} excluded positives among {int(drop.parents)} excluded parents contributed {drop.summary} to the full gain. The {int(keep.positives)} eligible positives among {int(keep.parents)} retained parents contributed {keep.summary} on those same full ranks. These two numbers sum to the full gain. They are not subgroup AP measurements.

{md(table.reset_index())}

The first two terms change the set and weight of positive terms. The last recalculates precision against the screened ranking. Within that last term, removing excluded controls first contributed {bridge.loc["controls_removed_first","summary"]}, followed by {bridge.loc["remaining_positives_removed","summary"]} when excluded positives also left the ranking. Those two pieces are order dependent. The interval for the net change includes zero. The size of the transfer gap is **inconclusive**.

**Largest positive terms in the original development gain** · {d.N} parents and {d.Ibc} Ibc. Ranks count through the end of each tie. Eligibility refers to the matched screen.

{md(examples[["parent","subtype","eligible","prior_role","villar_rank_last","aug_rank_last","term and 95% interval","valid"]])}

Only {int(examples.eligible.sum())} of these {len(examples)} named examples passed the screen. The largest contributor, SN {first.parent}, moved from rank {first.villar_rank_last} to {first.aug_rank_last}. A separate single-deletion diagnostic identified SN {leverage.parent} ({leverage.type}) as the largest absolute influence on the original contrast. This is a different question because deletion also changes other parents' ranks. [All positive terms and precision limits](positive_contributions.csv) · [Both directions and both populations](driver_examples.csv) · [Parent deletion diagnostics](full_leverage.csv) · [Year, class and support attribution](group_contributions.csv).

**Interval definitions.** All intervals are 95%. AP and group contribution estimates use {C["draws"]:,} paired parent draws with seed {C["seed"]}. The [two population intervals](AP.csv) use their own fixed sample sizes. The [change](AP_bridge.csv) uses common full-sample draws restricted to eligible members within each draw, preserving dependence. That gives a variable matched sample size. This is why the matched estimate has a slightly different interval in the nested calculation. Report no interval below {C["minimum_valid"]:,} valid draws. Individual pointwise contribution bounds hold the query scores fixed, omit draws with empty reference tails and are descriptive after sorting. They do not correct for selecting extreme cases. A zero-crossing interval is inconclusive. Counts, block sizes, ranks, diagnostic deletions, constants and hashes describe the observed inventory exactly. Wilson intervals accompany sample proportions. They treat membership in the observed blocks as fixed. They do not include uncertainty in learning new ties.

## 8. Generalizability and limitations

The evidence cannot establish a transferable ranking improvement, a causal effect of registry coverage, or performance on the sealed years. Development here is retrospective and partially reused. Bootstraps condition on fitted scores and omit retraining, shared survey products and earlier analytical choices. Deterministic checks do not validate the physical labels. The missing independent spectral review remains a scientific limitation. G7 is closed. R0 requires a new author decision before Step 1.
""")
