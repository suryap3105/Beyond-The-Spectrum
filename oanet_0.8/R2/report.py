"""Assemble the Step 2 author report from the committed development outputs."""
from experiment import *
from importlib.metadata import version
import re

def tab(cols,rows):return md(pd.DataFrame(rows,columns=cols.split("|")))
def n(r):return f"{r.N:,} / {r.Ibc}"
def sign(r):return f"{r.value:+.4f} [{r.low:+.4f}, {r.high:+.4f}]"
def execute(out):
    l=OUT/"ladder"; d=OUT/"diagnostics"
    a=read(l,"AP")
    q=a.query("population=='matched' and fold=='pooled' and metric=='difference'")
    shots=read(l,"ladder")
    choice=json.loads((l/"retained.json").read_text())
    require(choice["rank"]=="B" and choice["base_changes"]==["B"] and choice["use_Platt"] and
        shots.keep.to_list()==[False,True,False],"Narrative requires recorded result")
    ladder=tab("Attempt|Compared with|Stratified gain|Pooled gain|Decision",[
        (r.model,r.reference,r.primary,r.pooled,"Retain" if r.keep else "Do not retain") for r in shots.itertuples()])
    bounds=tab("Attempt|Analysis|Parents / Ibc|Valid paired draws|Gain with 95% limits|99% limits",[
        (r.model,r.analysis,n(r),r.valid,sign(r),f"[{r.low99:+.4f}, {r.high99:+.4f}]")
        for r in q[q.analysis.isin(["primary","pooled"])].itertuples()])
    def comparison(z):
        rows=[]
        for (pop,year,an),s in z.groupby(["population","fold","analysis"],sort=False):
            u=s.set_index("metric")
            rows.append((pop,year,an,n(s.iloc[0]),u.loc["reference","summary"],u.loc["candidate","summary"],sign(u.loc["difference"])))
        return tab("Sample|Season|Analysis|Parents / Ibc|Original AP|B AP|Paired change",rows)
    focus=comparison(a.query("model=='B' and fold=='pooled'"))
    annual=comparison(a.query("model=='B' and population=='matched' and fold!='pooled'"))
    diag=tab("Attempt|Reference|Parents / Ibc|AP|Paired change",[(r.model,r.reference,n(r),
        a[(a.model==r.model)&a.population.eq("diagnostic")&a.analysis.eq("pooled")&a.metric.eq("candidate")].summary.iloc[0],sign(r)) for r in
        a.query("population=='diagnostic' and metric=='difference' and analysis=='pooled'").itertuples()])
    b=read(d,"budget")
    def costs(s):
        return tab("Model|Season|Group|Parents / Ibc|Found / reviewed|False calls|Precision % = Ibc per 100 reviewed|Recall %",[
            (r.model,r.fold,r.group,n(r),f"{r.TP}/{r.reviewed}",r.FP,r.precision_pct,r.recall_pct) for r in s.itertuples()])
    main=costs(b.query("population=='matched' and fold=='pooled' and (group=='all' or (group=='covered' and model=='C'))"))
    slices=costs(b.query("population=='matched' and fold=='pooled' and model in ['original','A','B'] and group in ['failed','fitted','flagged','unflagged']"))
    secondary=costs(b.query("population=='full' and fold=='pooled' and group=='all'"))
    annualcost=costs(b.query("population=='matched' and model=='B' and group=='all' and fold!='pooled'"))
    queue=tab("Season|Parents / Ibc|Coverage %|Ibc coverage %|Scored calls|Referrals / Ibc|Work requested|Excess",[
        (r.fold,n(r),r.coverage,r.Ibc_coverage,r.reviewed,f"{r.referrals} / {r.referral_Ibc}",r.requested,int(r.above_seasonal_limit))
        for r in b.query("population=='matched' and model=='C' and group=='all'").itertuples()])
    g=read(d,"calibration").query("population=='matched' and fold=='pooled' and group in ['all','failed','fitted']")
    dist=read(d,"distributions").query("population=='matched' and fold=='pooled' and output=='raw' and group in ['all','failed','fitted']")
    loss=tab("Model|Group|Scored / Ibc|Output|Brier score|Ten-bin calibration error",[
       (r.model,r.group,f"{r.scored} / {r.scored_Ibc}",r.output,r.Brier,r.ECE) for r in g.itertuples()])
    distribution=tab("Model|Group|Scored / Ibc|Mean raw score|Median (Q1–Q3)|Distinct|Largest block|Tied parents",[
       (r.model,r.group,f"{r.scored} / {r.scored_Ibc}",r.mean if r.scored else "—",
       f"{r.median:.4f} ({r.p25:.4f}–{r.p75:.4f})" if r.scored else "—",r.distinct,
       int(r.largest_block) if r.scored else "—",int(r.tied) if r.scored else "—") for r in dist.itertuples()])
    maps=tab("Validation fold|Earlier OOF year|Calibration parents / Ibc|Mapping",[
         (r.fold,int(r.prior_year) if r.prior_n else "—",f"{r.prior_n} / {r.prior_Ibc}",
          "Identity" if r.identity else f"Platt, slope {r.slope:.4f}, intercept {r.intercept:.4f}") for r in read(l,"calibration_B").itertuples()])
    replay=read(OUT/"replay","replay")
    tests=read(OUT/"audit","checks")
    require(all(sha(OUT/r.stage/r.file)==r.replay_sha256 for r in replay.itertuples()) and tests.passed.all(),"Verification")

    paper=f"""
# OANet 0.8 · Basic photometry improves the matched ranking

**Surya** · 20 December 2026 UTC · Step 2 decision report · R2

**Retain variant B for further development checks.** It adds only basic measurements to the original augmented Villar–LightGBM model. For 397 matched parents including 51 Ibc, the registry-stratified gain in average precision (AP) is +0.0783 [0.0049, 0.1541]. The pooled gain is +0.0969 [0.0144, 0.1890]. Both pass the registered 95% rule. Both 99% intervals cross zero.

**The review lists tell a more limited story.** With ten slots per season, B would have found 16 of 51 Ibc in 40 reviews, compared with 13 in 39 originally. The net three additional detections came from parents with two successful fits. Each model still found six of the 26 Ibc with failed fits. Variant A found 17 overall but did not meet either ranking requirement. C would leave 193 referrals unresolved.

**Keep the final evaluation sealed.** Separate registry groups and individual seasons remain inconclusive. Development has already influenced the design. This result warrants a robustness review, without claiming independent validation or a proven increase in failed-fit recall.

![Paired AP differences and ten-review outcomes](../figures/comparison.png)

## Study question, data and preprocessing

Does explicit handling of missing fits improve the earlier augmented model on the population screened like the intended evaluation? The independent unit for resampling is the unique transient parent. The class of interest is Ib, Ic, Ic-BL or Ib/c. The registered 2020–23 matching criterion requires exact archived catalog agreement and exclusion of earlier role, roster and proximity matches. It leaves registry identity alone eligible. Full development is secondary. The 2019 validation outputs are diagnostic only.

Only the existing clean development observations were used. The maximum window is 90 observer days from the first retained detection within the original retrospective selection. Identical band times use median magnitude. A successful fit in each band defines fitted. Any failure means one or both bands failed. All predictors exclude host and registry data, identifiers, coordinates, broker, class and year. Some eligibility information may have become available after discovery. The R1 event-age association and unknown registry dates remain potential sources of selection leakage.

The original model has 19 features, including one success indicator per band. Three training-only deletion copies per parent retain the original masks and balanced weights. New summaries were computed separately after each deletion, with time measured from that copy's earliest retained visit. Actual counts can be zero. Unsupported values stayed missing. No imputation or extra observations entered the run. The [support masks](../../../R1/evidence/feasibility/support_by_parent.csv) preserve which shapes were unavailable.

## Methods and predetermined order

1. **A** added per-band failure reasons, detection counts and observed spans. An unsuccessful fit leaves its parameters missing.
2. **B** added only detection count, distinct epoch count, observed span, brightest measured magnitude and its time per band. First maximum wins a tie. Two distinct times are required for the last three measurements. The original fitted predictors are unchanged. No new slopes, duration, color or GP summaries entered B. Only 1/193 matched failures supported a complete shape, 0.52% [0.09%, 2.88%], including none of 26 Ibc. Basic summaries were available for 397/397 [99.04%, 100%]. Because A failed, B was evaluated against the original model without A's extra indicators.
3. **C** used the retained ranking on both-fit parents only. The remaining parents had no score or probability. A single bottom tie represents abstention only in all-parent AP. It never enters calibration. No manual classifications were simulated.

Rolling validation kept earlier-year training and the 60-day embargo. The four original combinations of 7 or 15 leaves and 80 or 160 rounds were selected using earlier eligible out-of-fold predictions. B used 7 leaves throughout, with 80 rounds through 2020 and 160 subsequently. The 2019 validation scores entered no choice, cutoff, budget or calibration. Its historical observations could train subsequent years under the embargo. [Fold boundaries](../ladder/folds.csv) · [Tuning B](../ladder/tuning_B.csv) · [B predictors](../ladder/features_B.json) · [Basic measurements](../ladder/basic.csv)

## Ranking results

AP measures performance across the ranking. The primary contrast averages within-registry-group AP differences with the original positive shares of 9/51 unflagged and 42/51 flagged. The pooled guard measures a single ranking across all matched parents. Its absolute AP has a different scale. Raw predictions alone determine ranking.

{ladder}

**Matched population and sensitivity.** All comparisons use identical parents across arms. Resample 2,000 times within each registry group for the weighted statistic, or across matched parents for the pooled guard. The conditions for retention are at least 1,000 valid draws and a strictly positive lower two-sided 95% percentile limit in both. The 99% sensitivity limits cannot revise the rule. No selection based on a subgroup or secondary metric is allowed.

{bounds}

**B versus the original model.** Each registry stratum is inconclusive individually. The weighted comparison estimates the average of their gains. It cannot establish that B generalizes to both groups. Full-development results are secondary.

{focus}

**Matched annual comparisons.** All four annual point gains are positive. Every annual interval includes zero. The 2022 fold contains five Ibc and has 1,991 valid draws. Only descriptive annual comparisons are shown. [All contrasts including 99% intervals](../ladder/AP.csv)

{annual}

## Review capacity for a single reviewer

One retrospectively ranked queue per peak calendar year has ten slots shared by all fit groups. No block is split or skipped. Candidate lists are alternative uses of the same slots. Counts describe existing labels among simulated selections, with no new spectra or human adjudication. Precision is also the number of Ibc per 100 reviews. Rates have pointwise Wilson 95% intervals. Fewer than five detections or positives is fragile. Counts, model settings, tie sizes and workloads are exact records.

### Matched population over four seasons

{main}

A has the largest point yield at the fixed budget, one more than B. That cannot substitute for passing both AP comparisons. B's 35 missed Ibc and 24 false calls limit any deployment claim. No paired improvement in fixed-budget precision is claimed.

{slices}

B selected six Ibc in 22 failed-fit reviews, versus six in 23 originally. It selected ten fitted Ibc in 18 reviews versus seven in 16. These are net counts and need not refer to the same parents. A found ten failed-fit Ibc while allocating 29 reviews to failures. Of B's 16 detections, 14 were registry flagged. The unflagged yield rests on only two positives found.

{annualcost}

All four B score blocks at rank ten were singletons. The prior model's 2022 block crossed the cap. [Tie audit](../diagnostics/boundaries.csv) · [Calls and unresolved referral flags](../diagnostics/decisions.csv) · [Budgets and fit groups](../diagnostics/budget.csv)

### C and referral feasibility

{queue}

C preserved the ordering on its 204 covered parents with 25 Ibc. Its covered AP is 0.5582 [0.3697, 0.7310], identical to B on those same parents. Its 64.00% [44.52%, 79.75%] covered recall excludes 26 positive abstentions. Counting all 51 Ibc, recall falls to 31.37% [20.33%, 45.03%]. Coverage is 51.39% [46.48%, 56.27%] of all parents. The 40 scored calls exhaust capacity before the 193 referrals. No referral is credited with an outcome.

### Full development as a secondary comparison

{secondary}

The full population gives an important qualification. B improves overall ranking but finds 14 Ibc at this cap versus 15 originally. A change in AP need not produce a higher yield at a particular capacity.

## Probability calibration and fit-specific reliability

The diagnostic Platt fit uses only the latest eligible earlier out-of-fold year before each embargo, clipped logits and a positive slope, with identity when unsupported. The 2020 predictions have no eligible earlier calibration year. C uses covered prior scores alone. Platt selection is separate from ranking and requires the paired upper 95% Brier-change bound below zero, a nonincreasing observed ten-bin error and at least 1,000 valid draws per contrast.

{maps}

**Retain Platt for B.** Among 397 matched parents and 51 Ibc, B's paired Brier change is −0.0259 [−0.0455, −0.0063]. Ten-bin expected calibration error changes by −0.0632 [−0.1111, −0.0174]. The two contrasts each have 2,000 valid draws. This compares B with its own raw output. It does not establish better calibration than the original Platt model. On the fitted subgroup both point losses rise after mapping. Interpret them as diagnostics with wide uncertainty, without switching mappings by group.

![Per-fit reliability and cumulative score distributions](../figures/reliability.png)

Both loss measures are better when lower. Expected calibration error weights each bin's absolute probability–frequency difference by occupancy. Bins are left-closed and right-open, with one in the final bin. Conditional percentile 95% intervals resample parents. C's overall score losses apply only to covered parents. Empty bins have undefined frequencies. Unscored subgroups have undefined losses.

{loss}

### Score distributions

Raw empirical quantiles, distinct levels and tied counts summarize pooled predictions. Mean scores include bootstrap 95% limits. In matched failures the largest tied group fell from 37 to two with B. The greater score resolution did not yield extra failed-fit detections at K = 10.

{distribution}

[Paired calibration tests](../ladder/calibration_gate.csv) · [Ten bins and Wilson intervals](../diagnostics/reliability.csv) · [All Brier and error results](../diagnostics/calibration.csv) · [Raw and mapped distributions including individual years and one or neither fit](../diagnostics/distributions.csv)

## Separate first validation fold

{diag}

The 2019 diagnostic contains 322 parents including ten Ibc. Its training history has only 21 parents with two Ibc. Its predictions are never pooled into these selection results.

## Reproducibility, limitations and R2

[Preregistration](../../../preregistration/2026-12-20_R2_failed_fits.md) at 51051c8 precedes scoring. [Design SHA-256](../../../configs/R2_failed_fits.json) is {PIN}. The [attempt record](../ladder/ladder.csv) extends the [development history](../../../R0/evidence/development_paths.md). The [retained specification](../ladder/retained.json) identifies a development choice only.

The original 4,607 validation scores and mapped probabilities reproduced exactly. All {len(replay)} [numerical outputs](../replay/replay.csv) matched byte for byte on fresh execution. All {len(tests):,} [computational checks](../audit/checks.csv) passed, including direct repeated-index scikit-learn AP calculations, eligibility and tie tests, time checks, measurement reconstruction and reliability verification. [Runtime versions](../replay/versions.json)

These checks establish computational agreement. Repeated development use, multiple sequential comparisons, correlated survey inputs and unavailable registry dates limit inference. Parent bootstrap intervals condition on the saved predictions. They omit retraining variability and possible dependence across parents. Catalog agreement alone does not independently establish class truth. The earlier power scenarios used a different pair of models and cannot guarantee detection for B. There has been no independent human spectral assessment, independent statistical sign-off or prospective test.

**Stop at R2.** Recommend a separate GO for Step 3 robustness checks on B. The [later photometry proposal](../../FUTURE_WORK.md) is documentation only. No new observations were requested or used. G7 remains sealed. H/B remain frozen. V11 stays closed. No submission.
"""
    write(out/"R2_report.md",paper)
    links=[s for s in re.findall(r'\]\(([^)]+)\)',paper) if not s.startswith("http")]
    for link in links:
        p=(OUT/"review"/link).resolve()
        require(p.is_relative_to(ROOT) and p.is_file(),link)
    print("Links",len(links),"SHA-256",sha(out/"R2_report.md"))
if __name__=="__main__":
    with run("review") as out:execute(out)
