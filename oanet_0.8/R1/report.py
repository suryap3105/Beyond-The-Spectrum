"""Turn the frozen Step 1 tables into an author-facing report. No modelling."""
from base import *
def tab(columns,rows):
    return md(pd.DataFrame(rows,columns=columns.split("|")))
def size(x):return f"{x.N:,} / {x.Ibc}"
def armname(k):return "Augmented" if k=="final_raw" else "Baseline"
def draw_tables(cap):
    budget=read(cap,"budget")
    boundary=read(cap,"boundary")
    inventory=read(cap,"distinct")
    def summary(pop):
        d=budget.query("population==@pop and status=='all' and fold=='pooled'")
        return tab("Model|K|Reviewed / slots|Ibc found|False calls|Precision % = Ibc per 100 reviews|Recall %|Ibc per 100 slots",
                   [(armname(x.arm),x.K,f"{x.reviewed}/{int(x.slots)}",x.TP,x.FP,x.precision_pct,x.recall_pct,x.Ibc_per_100_slots)
                    for x in d.itertuples()])
    def ties(pop):
        z=inventory[inventory.population.eq(pop)]
        rows=[]
        for (a,year),g in z.groupby(["arm","fold"],sort=False):
            g=g.set_index("status")
            sizes=[size(g.loc[k]) for k in ["failed","fitted"]]
            distinct=" / ".join(str(g.loc[k,"distinct"]) for k in ["all","failed","fitted"])
            entries=[]
            for k in C["caps"]:
                edge=boundary.query("population==@pop and arm==@a and fold==@year and K==@k and edge=='nominal'").set_index("subgroup")
                fc,bc=[int(edge.loc[l,"tied_mass"]) for l in ("failed","fitted")]
                used=edge.loc["all","reviewed"]
                entries.append(f"{fc} / {bc} → {used}")
            rows.append([armname(a),year,*sizes,distinct,*entries])
        return tab("Model|Year|Failed n / Ibc|Fitted n / Ibc|Distinct all / failed / fitted|K=5|K=10|K=20",rows)
    d=budget.query("population=='matched' and fold=='pooled' and arm=='final_raw' and K==10 and status in ['failed','fitted','registry','no_registry']")
    sub=tab("Matched group|n / Ibc|Found / reviewed|Precision %|Recall %|Under five detections",
            [(x.status.replace("_"," "),size(x),f"{x.TP}/{x.reviewed}",x.precision_pct,x.recall_pct,"Yes" if x.fragile else "No") for x in d.itertuples()])
    return summary("matched"),summary("full"),ties("matched"),ties("full"),sub
def execute(out):
    cap=OUT/"capacity"
    m,f,tm,tf,sub=draw_tables(cap)
    reg=read(OUT/"age","registry_AP")
    rank=read(cap,"ranking")
    age=read(OUT/"age","age_models")
    cal=read(OUT/"age","calendar")
    require(json.loads((OUT/"age/rule.json").read_text())["age_triggered"],"Rule mismatch")
    rows=[]
    for label,q in [("Primary · weighted",reg.query("stratum=='positive_share_weighted'")),
                    ("Flagged",reg.query("stratum=='registry'")),("Unflagged",reg.query("stratum=='no_registry'")),
                    ("Matched · pooled guard",rank.query("population=='matched' and fold=='pooled'")),
                    ("Full · secondary",rank.query("population=='full' and fold=='pooled'"))]:
        a=q.set_index("arm")
        rows.append([label,size(a.iloc[0]),*[a.loc[v,"summary"] for v in ("augmented","baseline","difference")],a.loc["difference","valid"]])
    perf=tab("Population|n / Ibc|Augmented AP|Baseline AP|Paired AP gain|Valid draws",rows)
    annual=tab("Peak year|Matched controls n / Ibc|Registry flag, %|Initial backfill|Recruitment|Other union only",
         [(x.year,size(x),x.exposure,x.backfill,x.recruitment,x.other_union_only) for x in cal.query("population=='matched' and family=='controls'").itertuples()])
    slopes=tab("Population|Sample|n / Ibc|Flagged|Crude OR|Adjusted OR|Adjusted p",
        [(pop,name,size(g.iloc[0]),g.iloc[0].exposure,g.iloc[0].summary,
          g.iloc[1].summary if g.iloc[1].status=="ok" else g.iloc[1].status,
          f"{g.iloc[1].p:.3g}" if g.iloc[1].status=="ok" else "—")
          for (pop,name),g in age.groupby(["population","sample"],sort=False)])
    av=read(OUT/"feasibility","support").query("population=='matched' and fold=='all' and family=='all'")
    support=[]
    for name in ["g_basic","r_basic","g_rise","r_rise","g_decline","r_decline","g_slopes","r_slopes","both_slopes",
                 "g_duration","r_duration","both_duration","color","complete_shape"]:
        a=av[av.measure.eq(name)].set_index("status")
        def count(k):
            x=a.loc[k]
            return f"{x.available} ({x.Ibc_available}) · {x.pct}"
        support.append([name.replace("_"," "),count("failed"),count("neither"),count("one"),count("fitted")])
    features=tab("Available measure|Any failure 193 / 26|Neither fit 84 / 12|One fit 109 / 14|Both fit 204 / 25",support)
    powtab=pd.concat([read(OUT/q,"power") for q in ("power","strat_power")])
    refs=pd.concat([read(OUT/q,"references") for q in ("power","strat_power")])
    methods={"score_displacement":"Pooled · positive score shift","fixed_shape":"Pooled · fixed shape",
             "stratified_fixed_shape":"Stratified · fixed shape","joint_fixed_shape":"Both tests · fixed shape"}
    power=tab("Design n / Ibc|Method|80% AP gain [MC 95%]|Detection at crossing|Previous gain|Previous detection",
            [(size(x),methods[x.method],x.MDE_MC95,x.power,f"{x.previous_gain:.5f}",x.previous_power) for x in powtab.itertuples()])
    context=tab("Design n / Ibc|Method|Near zero|Near +0.0149|Near +0.0575",
            [[size(g.iloc[0]),methods[method],*[f"{x.actual:+.5f} → {x.power}" for x in g.itertuples()]]
             for (_,method),g in refs[refs.reference.ne("unshifted")].groupby(["design","method"],sort=False)])
    joint=read(OUT/"strat_power","joint_draws")
    lost=int((NBOOT-joint.valid_stratified).sum())
    nchecks=len(read(OUT/"checks","checks"))
    replay=read(OUT/"verification","replay_match")
    require(replay.matched.all() and all(sha(OUT/x.file)==x.replay for x in replay.itertuples()),"Review verification")
    paper=f"""
# OANet 0.8 · What can this sample establish?

**Surya** · Step 1 decision report · 20 December 2026 UTC · R1 awaiting author decision

**Keep G7 sealed.** The apparent advantage in the wider development set becomes inconclusive among the 397 eligible parents, 51 of them Ibc. Registry exposure is more common in older controls. The primary comparison now accounts for exposure, with a separate requirement to pass the pooled comparison too.

**Choose capacity before model changes.** I recommend 10 reviews per season, the middle option proposed before this analysis. In four matched seasons that would have used 39 slots and found 13 of 51 Ibc, with recall 25.49% [15.55%, 38.87%]. The data support basic measurements on every failed fit. Only one of 193 failed fits supports the complete two-band feature set.

**A small improvement will usually go undetected.** Under the registered simulations neither design has 80% power for either historical gain. Step 2 would be an exploratory study of failed fits. R1 gives no reason to spend the one final evaluation.

## Study design and data

The question is whether an augmented Villar–LightGBM ranking identifies more Ibc than the unaugmented baseline under a limited review budget. The target includes Ib, Ic, Ic-BL and Ib/c. Ibn, Icn and Ca-rich remain separate. Each parent is one transient. Scores are frozen, raw, rolling out-of-fold predictions. No new classifier, calibration, threshold tuning or label changes were made.

Use the identical eligibility predicate for every comparison of matched parents. Require literal BTS and archived TNS agreement and exclude matches to the prior role, research roster and proximity screens. Registry identity alone remains eligible. [R0](../../../R0/evidence/R0_report.md) and the [split code](../../../src/protocol.py) support one common rule, so no controls were rebuilt. Matching here means applying the same eligibility screen. There is no one-to-one pairing of a control with an Ibc.

The 2020–23 matched cohort is primary. Full development is secondary. The 2019 validation fold is shown separately and excluded from every decision. Values in brackets give 95% intervals. Counts, sample definitions, ranks, timestamps and capacity limits are exact records or design choices. Proportions use pointwise Wilson limits conditional on the observed decisions. Counts below five positives or detections are fragile. Parent resampling cannot capture all shared survey or calibration dependencies.

## Registry timing and potential leakage

| Record | Source snapshot date | Known processing time, UTC on 20 December 2026 |
| --- | --- | --- |
| Development controls | Unknown | Backfill joined at 18:28:56. Extended screen assembled at 18:39:10 |
| Sealed lock receipt | Unknown | Screen replayed at 18:53:55. Receipt issued at 18:54:35 |

[Initial join](../../../src/dataset.py) · [Union code](../../../src/exposure.py) · [Lock code](../../../src/lock.py) · [Processing chronology](../age/chronology.csv)

Both cohorts inherit a precomputed union. It combines the backfill, historical recruitment registry, envelope roster and exclusion lists. The flag lacks per-source membership dates. Neither the historical catalog cutoff nor lock creation dates the input snapshots. No row of the later window was consulted. A true object-to-registry lag cannot be recovered.

The preregistered proxy is elapsed time from the first retained detection to the original extended screen, in years of 365.25 days. With one common origin, changing the origin shifts the intercept only. Age is perfectly confounded with event calendar time. A logistic regression estimates the exposure odds ratio per additional year with robust HC1 Wald limits. Adjust for broker and Ia versus II among controls, broker alone for Ibc. All matched Ibc come from one broker so that adjusted coefficient is unidentified.

{slopes}

{annual}

Older matched controls have higher odds of registry exposure after adjustment. The variation across years is not monotone. Time available for registration, changing source coverage and selection could each contribute. This cannot establish a causal lag, differences in label quality or the reason for any later-window imbalance. See [age ranges](../age/age_ranges.csv), [models](../age/age_models.csv) and [calendar and origins](../age/calendar.csv).

**Selection leakage is possible.** Registry membership, exact catalog agreement and prior-use flags may encode information acquired after the event. They must stay out of predictions, calibration and tie breaking. Registry status is used only for study design and reporting. A missing flag cannot certify absence of a prior use.

## Performance and the primary test

The adjusted control lower bound exceeded one, activating the [registered rule](../age/rule.json). Estimate average precision (AP) separately within each registry group. Weight the two differences by the original Ibc shares, 42/51 flagged and 9/51 unflagged. This removes cross-group ranking comparisons. Its absolute AP has a different meaning from pooled AP.

{perf}

For each contrast the same parents contribute to both models. Draw 2,000 paired bootstrap samples, independently within each registry group for stratified AP and across all eligible parents for pooled AP. Equal scores enter together. Report percentile limits, requiring at least 1,000 valid samples. Only the difference column tests a model advantage. The arm-specific limits describe the scores separately.

**No matched improvement has been demonstrated.** Any later promotion requires both the primary weighted and the pooled matched lower limits above zero. An interval containing zero or insufficient valid draws means inconclusive. An interval entirely below zero indicates worse performance. Full-development gains cannot override this rule. The current G7 pooled comparison stays unchanged.

[Within-group results](../age/registry_AP.csv) · [Pooled and annual AP](../capacity/ranking.csv) · [Development decision history](../../../R0/evidence/development_paths.md)

## What can a seasonal review budget find?

Use a peak calendar year as a retrospective season. I recommend **K = 10** on capacity grounds, pending Surya's choice. The three proposals of 5, 10 and 20 initial reviews per season roughly correspond to half, one or two nights of historical SEDM throughput at about ten targets a night. This uses one unique target per review and at most one first spectrum as a planning scale. Actual access, brightness limits, visibility, weather, repeats and human availability are unknown. [Blagorodnova et al.](https://doi.org/10.1088/1538-3873/aaa53f) and [Rigault et al.](https://arxiv.org/abs/1902.08526) describe the instrument context.

Replace the prior recall-based rule for future development. Sort each season by exact descending score. Include the longest prefix of whole equal-score groups that fits. If the next group crosses K, stop. Do not skip, split, backfill, randomly order or use fit status. A group ending exactly at K is included. Only then pool across years. This is a retrospective list. It cannot show what a real-time queue would have achieved.

### Primary population · 397 parents, 51 Ibc

{m}

At K = 10, the augmented arm would find 13 Ibc in 39 reviews and the baseline 10 in 27. The two arms spend different amounts even under the same cap. The extra detections alone cannot establish an efficiency advantage. At K = 20, 23 of 80 augmented slots go unused. Report both actual yield and yield per available slot.

The following groups describe the same K = 10 augmented decisions. There is one queue per year. Group rows overlap across the two breakdowns. Only one unflagged positive would have been found, making that estimate particularly fragile.

{sub}

### Secondary population · 4,285 parents, 206 Ibc

{f}

[Every season, cap, status and registry group](../capacity/budget.csv) · [Development decisions](../capacity/decisions.csv)

### Distinct scores and ties

Failed means at least one unsuccessful Villar fit. Fitted means two successes. Distinct levels are counted separately within each group and can overlap. Each K cell gives **failed / fitted parents tied at nominal rank K → total selected that year**. A singleton has zero tie mass. An entire tied block counts even if it fits exactly. The [boundary audit](../capacity/boundary.csv) includes every exact score, first and last rank, block size, group count and share with Wilson limits at the nominal, last included and first excluded levels.

**Matched folds**

{tm}

**Full folds**

{tf}

The 2020 matched augmented tie spans ranks 3–10. It is excluded at five and included at ten. In 2022 a 22-parent matched block spans ranks 10–31, leaving nine reviews at both ten and twenty. The [177-parent fitted tie](../capacity/block177.csv) sits at ranks 744–920 in the full 2022 augmented fold of 922 parents and 35 Ibc. It includes one Ibc and occupies 19.20% [16.79%, 21.87%] of that fold. All three caps exclude it. Boundary tests at 743, 744 and 919 exclude all 177. At 920 all 177 enter.

**Diagnostic 2019 only.** Among 322 parents with 10 Ibc the augmented arm has three distinct scores overall, three among 216 failed parents with seven Ibc, and two among 106 fitted parents with three Ibc. The baseline has one level in each group. There is no budget or threshold for this fold. [Full inventory including one-band and neither-band fits](../capacity/distinct.csv)

### Full precision–recall curves

The first figure separates a single pooled score cutoff from ranking to a common cap independently within each season. A step over several parents does not make an intermediate cutoff available. Precision is undefined without a review. The tables provide every level, the sample sizes, flags for small cells and pointwise 95% intervals.

![Pooled curves and year-specific review capacity](../figures/precision_recall.png)

![Every annual validation curve with 2019 separate](../figures/seasons.png)

[Observed levels](../capacity/pr_curves.csv) · [All integer caps](../capacity/seasonal_path.csv)

## Can variant B measure a light-curve shape?

**Most failed fits lack the observations for the complete feature set.** Of 193 matched parents with at least one failed fit, including 26 Ibc, just one supports the full shape, 0.52% [0.09%, 2.88%]. None of the 26 Ibc do, {rate(0,26)}. Basic summaries remain available for all. Requiring complete shapes would remove nearly every failure and select a different population.

Each cell shows parents with the measurement, Ibc among them in parentheses, then the percentage of the column's parents with its Wilson limits. Fewer than five supported parents or Ibc is especially fragile. The first column combines the next two groups.

{features}

Only retained g and r photometry within 90 observer days from first retained detection was counted, subject to earlier retrospective sample selection. Identical band times use the median magnitude. A basic summary needs two distinct times. Each slope needs two epochs strictly on its side of the brightest observed point, reaching at least one day away. Duration requires both fainter brackets at 0.75 mag below peak brightness. Color requires g within one day of the r maximum. A complete shape needs both slopes and duration in both bands plus color. No extrapolation, Gaussian process or new predictor was evaluated.

These counts measure availability only. Sparse features can still be tested with missing entries preserved. A human referral may be appropriate for some objects. Sending all 193 failures for review would exceed even 80 combined slots before any fitted objects are reviewed. Variant C cannot assume free or correct human classifications. No variant has run.

[Per-band and joint support by year and family](../feasibility/support.csv) · [Epoch counts](../feasibility/epoch_distribution.csv) · [Support flags](../feasibility/support_by_parent.csv)

## Power and uncertainty

**Neither design reliably detects the gains observed so far.** The first attainable pooled AP gains meeting 80% detection were +0.1328 in the matched design and +0.1057 in the count-only design under the simulated score shift. The primary matched stratified analysis with its pooled guard requires roughly +0.1187 under a separate fixed-shape approximation. These answer different questions. There is no unique sample-size-only threshold for AP.

{power}

For the 37-Ibc design, detection jumps from 74.8% to 85.4% between adjacent attainable gains. The identical Monte Carlo limits at the crossing reflect the discrete jump. They do not imply biological precision. The designs have different positive fractions. AP depends on prevalence, so a smaller absolute threshold need not indicate stronger evidence.

![Probability of a strictly positive lower bound against the simulated population AP gain](../figures/power.png)

### What would happen near the earlier gains?

Each cell gives the closest achievable gain followed by detections out of 1,000 synthetic cohorts and Wilson 95% limits. The closest attainable score-shift effect can differ from the target. Near-zero results describe only that simulated distribution.

{context}

### Simulation assumptions

- The first design has 397 parents and 51 Ibc. The second uses only the existing receipt totals of 956 parents and 37 Ibc. Both use paired augmented and baseline scores sampled from the matched development library conditional on class. Nothing here estimates the later score distribution, actual label quality, fit-failure rate or registry mix.
- Draw 1,000 synthetic cohorts with fixed class totals. In each, resample parents 2,000 times with replacement, preserving score pairs. Detection requires a lower 2.5th percentile of paired AP gain strictly above zero with at least 1,000 valid draws. Both pooled designs had all 2,000 draws valid in every cohort.
- For the primary pooled simulation, shift only synthetic positives' augmented log odds while leaving both arms' controls and the baseline fixed. Enumerate score crossings. Evaluate population AP at the design prevalence and find each cohort's first successful crossing. This favorable assumption can resolve positive–control ties. Such a label-dependent shift could never be deployed. No parent score was changed.
- As a sensitivity, preserve the ties and shift the contrast at fixed uncertainty on a 0.0001 AP grid. For stratification, sample within class and registry for the matched cohort, then resample paired parents within registry for its primary statistic and across the same cohort for its pooled guard. The joint sensitivity assumes the same additive gain in both. A total of {lost:,} of 2,000,000 stratified resamples lacked support, leaving at least {joint.valid_stratified.min():,} valid per cohort. At least {joint.valid_pooled.min():,} were valid for the pooled guard. No cohort fell below the minimum.
- Invert Wilson limits on detection probability for the 95% Monte Carlo interval of each minimum detectable effect. These intervals describe finite simulation error only. They omit library uncertainty, shared reference products, temporal drift, changes in score dependence, label error and retraining variability. A real gain below these levels is quite possible even when the paired interval crosses zero.

[Pooled thresholds](../power/power.csv) · [Reference gains](../power/references.csv) · [Simulation cohorts](../power/outer.csv) · [Detection curve](../power/power_steps.csv) · [Stratified thresholds](../strat_power/power.csv) · [Joint cohorts](../strat_power/joint_draws.csv) · [Joint reference gains](../strat_power/references.csv)

## Reproducibility and scientific limits

This REFORMS-oriented record describes purpose, sampling, proxies, preprocessing, leakage, models, evaluation, uncertainty and limits. [Registration](../../../preregistration/2026-12-20_R1_design.md) at 6f142d6 precedes execution. [Configuration](../../../configs/R1_design.json) SHA-256 is {PIN}. Each task has a run receipt. Seed {SEED} anchors the registered resampling.

**Computational checks.** All {nchecks} [checks](../checks/checks.csv) passed, including independent score-level precision–recall calculations, direct rank and percentile checks and the fitted tie boundaries. A new offline run reproduced all {len(replay)} [numerical and figure files](../verification/replay_match.csv) byte for byte, excluding time-dependent receipts. [Runtime versions](../verification/environment.json)

**Scientific limits.** Prior development results prompted this amendment. Development selection, uncertain exposure dates, incomplete shapes and historical labels prevent a confirmatory interpretation. Neither the replay nor the simulation provides independent spectra, a prospective cohort or external statistical approval. A paper on temporal selection and classification reliability remains justified as a diagnostic study. A claim of improved future classification would be premature.

**R1 stop.** Surya must choose a seasonal cap and approve Step 2 before any variant work. The registered order is A, B, C. Human workload accounting and open implementation details must be fixed before scoring. H and B remain frozen. V11 stays closed and G7 stays NO-GO. No submission.
"""
    write(out/"R1_report.md",paper)

if __name__=="__main__":
    with run("review") as out:execute(out)
