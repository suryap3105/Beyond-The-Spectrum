"""Write the author decision note from recorded development outputs only."""
from common import md, write, run, OUT, Path, json, REP, SEED
from recall_policy import guard, eligible, digest, PROPOSED, AMENDMENT, OLD_SHA, prop
import pandas as pd
import re

def table(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")

def render():
    guard()
    cfg=json.loads(Path(PROPOSED).read_text())
    sha=digest(PROPOSED)
    if Path("preregistration/recall_candidate.sha256").read_text().split()[0]!=sha:raise ValueError("Changed configuration")
    clean=json.loads((OUT/"dev_reproduction.json").read_text())
    repeat=json.loads((OUT/"amendment_reproduction.json").read_text())
    if clean["different"] or repeat["different"]:raise ValueError("Resolve replay discrepancies")
    tests=(OUT/"unit_tests.txt").read_text()
    if not tests.strip().endswith("OK"):raise ValueError("Tests failed")
    n_tests=int(re.search(r"Ran (\d+) tests",tests).group(1))
    pins=table("recall_pins")
    direct=table("recall_bootstrap_check")
    if not pins.match.all() or not direct.passed.all():raise ValueError("Cross-check failed")
    q=table("recall_calls")
    q["scope"]=q.scope.astype(str)
    old,z=q[q.scope.eq("primary")].set_index("policy").loc[["final_old","final_new"]].itertuples()
    prec=table("recall_differences")
    if not eligible(prec):raise ValueError("Failed rule")
    delta=prec[prec.scope.eq("primary")].set_index("contrast")
    disp=delta.loc[["recall_minus_final_old","precision_minus_final_old","precision_minus_prevalence",
        "recall_minus_baseline_new","precision_minus_baseline_new","workload_minus_baseline_new"],
        ["summary","valid","deletion_min","deletion_max"]].round(5)
    disp.index=["Recall vs original","Precision vs original","Precision vs prevalence","Recall vs revised baseline",
        "Precision vs revised baseline","Call rate vs revised baseline"]
    disp.index.name="Revised augmented"
    byyear=q[q.policy.eq("final_new")].copy()
    small=q[q.scope.eq("primary")].copy()
    small["policy"]=small.policy.map(dict(final_old="Augmented, original",final_new="Augmented, revised",
        baseline_old="Villar, original",baseline_new="Villar, revised"))
    cols=["TP","FP","FN","sensitivity","purity","workload"]
    rename={"sensitivity":"Recall","purity":"Precision","workload":"Flagged"}
    cuts=table("recall_thresholds")
    spec=cuts[cuts.arm.eq("final")&cuts.year.eq(2024)].iloc[0]
    sens=table("recall_threshold_deletions")
    leave=sens[sens.arm.eq("final")&sens.year.eq(2024)]
    if leave.cut.nunique()!=1:raise ValueError("Threshold varied in sensitivity")
    support=table("recall_support")
    no=support[support.scope.eq("prior_available")&support.band_support.eq("0")].iloc[0]
    bands=support[support.scope.eq("primary")].copy()
    tie=table("recall_boundary").query("block=='equal'")
    eq=tie[tie.bands.eq(0)].iloc[0]
    assert len(tie)==1 and eq.N==spec.ties and no.calls==no.N
    all_ap=table("registry_AP")
    ap=all_ap[all_ap.arm.eq("paired")]
    exposure=table("registry_comparability")
    exposure=exposure[exposure.period.eq("primary")]
    flagged=exposure[exposure.category.ne("all")].copy()
    matched=table("registry_calls").query("scope=='matched' and arm=='final'").set_index("registry")
    rd=table("registry_recall_differences").query("scope=='matched' and arm=='final'").iloc[0]
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    res=table("recall_resolution")
    middle=res.iloc[receipt["Ibc"]//2]
    additional=z.TP-old.TP
    extra=z.FP-old.FP
    total=z.calls-old.calls
    # Check whether the net change also represents newly recovered positives.
    pp=table("recall_development").query("fold>=2020")
    lost=int((pp.final_old&~pp.final_new&pp.y.eq(1)).sum())
    gained=int((~pp.final_old&pp.final_new&pp.y.eq(1)).sum())
    assert gained-lost==additional
    budget={"net_extra_Ibc":additional,"newly_recovered":gained,"original_detections_lost":lost,"net_extra_FP":extra,
        "net_extra_reviews":total,"extra_FP_per_net_recovery":extra/additional,
        "false_calls_from_zero_fits":prop(int(no.FP),int(z.FP)),"extra_reviews_per_net_recovery":total/additional}
    write(OUT/"recall_workload.json",json.dumps(budget,indent=2))
    write(OUT/"recall_review.md",f"""# OANet 0.8 | Development recall review

Surya · 20 December 2026 UTC · G7 NO-GO remains in effect

**The revised rule recovered {z.TP} of {z.Ibc} Ibc and produced {z.FP} false calls.** The original rule recovered {old.TP} with {old.FP} false calls. The new rule passes both development criteria. It is a candidate for a retrospective screening study. A team would need to review {z.calls} of {z.N} objects in this development sample. No follow-up budget has been specified. I would not use these decisions as automatic classifications.

The author declined opening the test window after seeing the original development results. The [dated amendment](../{AMENDMENT}) was committed at e9b3f58 before evaluating the revised decisions. The change is exploratory because it follows a disappointing development result. Only **one** new rule was tried. No model was retrained for this change, and the scores, ranking, calibration and feature inputs were held fixed. The clean reproduction of the original fit ran separately. [Original record](phase6_summary.md) · [Amended configuration](../{PROPOSED}).

![Recall and screening workload](../figures/recall_development.png)

## What changed

Each year uses the latest eligible past year of out-of-fold scores. The original rule maximized recall subject to at least half of the prior validation year's calls being correct. The new rule takes the highest score threshold that recovered at least half of that prior year's eligible positives. It includes ties, preserves the 60-day observation embargo and abstains when eligible history is absent. The 2019 validation fold supplies no cutoffs. The original {old.TP}/{old.Ibc} result came from yearly cutoffs. The previously proposed single cutoff of {spec.original} was derived afterward and has no held-out measurement.

For the proposed window, {int(spec.eligible)} eligible 2023 parents included {int(spec.Ibc)} Ibc. The raw cutoff is {spec.raw_cut:.17g}, and the fixed Platt map gives **{cfg["final"]["cutoff"]}**. The unaugmented reference uses the same target with raw cutoff {cfg["baseline"]["cutoff"]}. The original [configuration](../configs/final_model.json) is preserved. H and B keep their original policies. V11 stays closed.

## What it costs

Brackets below are Wilson 95% intervals for proportions and paired percentile 95% intervals for differences. Undefined precision means zero calls. Results with fewer than five detections are fragile.

{md(small[["policy",*cols]].rename(columns=rename))}

The change recovered {gained} new Ibc and lost {lost} old detections. It added {total} reviews and {extra} false calls, or **{extra/additional:.2f} additional false calls per net recovery**. [Workload accounting](recall_workload.json) · [All counts and false-positive rates](recall_calls.csv).

{md(disp.reset_index())}

Differences are fractions. The revised rule needed positive lower bounds for the gain in recall and for precision above development prevalence. Both passed. Precision fell relative to the original. Against revised Villar, higher recall came with a higher call rate. The precision difference is inconclusive. The two arms did not have a matched review budget. The final two columns are the ranges obtained by deleting one evaluation parent at a time with decisions fixed. Bootstrap intervals use {REP:,} matched parent draws and seed {SEED}. They condition on previously fitted models and thresholds. They omit refit uncertainty, unresolved shared survey products and the selection of this question after development. [Paired statistics](recall_differences.csv).

## Chronology and sparse curves

{md(byyear[["scope",*cols]].rename(columns=rename))}

The primary result includes 2020, which had no eligible prior year. The prior_available row covers 2021–23 only. The 2019 row is separate. The historical target need not hold the next year. The selected cutoff for the proposed test was never applied to the test. Deleting each of the {len(leave)} positives from the prior-year cutoff calculation in turn gave the same probability cutoff of {leave.cut.min():.10f} each time with the probability map fixed. [Eligible histories](recall_thresholds.csv) · [Cutoff sensitivity](recall_threshold_deletions.csv).

The [exploratory fit diagnostic](../preregistration/2026-12-20_cutoff_diagnostic.md) followed discovery of a large tie. Of the {int(spec.prior_calls)} prior-year objects at or above the raw cutoff, {int(eq.N)} shared the boundary score. None of those had a successful fit in either band. That block contained {int(eq.Ibc)} Ibc and {int(eq.controls)} controls. Fewer than five positives contributed. These counts describe the sample used to choose the cutoff.

{md(bands[["band_support","N","Ibc","TP","FP","recall","precision"]])}

Band support counts successful fits. The “any” row combines one and two. During 2021–23 every one of the {no.N} objects with neither fit was flagged. They accounted for {budget["false_calls_from_zero_fits"]} of all false calls. Within each fitted model, identical inputs for objects lacking both fits prevent ranking members of that group. No objects were removed and no second policy was tested. [Boundary composition](recall_boundary.csv) · [Yearly fit audit](recall_support.csv) · [Largest score ties](recall_ties.csv).

## Registry exposure and label comparability

The only final-window information used is the [creation receipt](../preregistration/FINAL_LOCK.json) and its [creation checks](../src/lock.py). Registry-only means an identity hit without an identified protected role or unresolved proximity hit. The full denominator includes development objects with those roles. The matched denominator applies identical role, proximity and archived agreement filters before computing the share. Differences are locked minus development, with Newcombe 95% intervals. The imbalance flag uses a ten-percentage-point absolute difference.

{md(flagged[["category","comparison","locked","dev","summary","imbalance","interpretation"]])}

The matched Ibc share difference is inconclusive. The controls show a large difference. Registry-only exposure in the locked sample occurs only among positives. A registry hit cannot establish whether a spectrum was correctly classified. Both samples required literal archived BTS and TNS agreement, which is not independent spectral review.

On matched development parents, revised recall with a registry hit was {matched.loc[True,"recall"]}. Without a hit it was {matched.loc[False,"recall"]}. The difference was {rd.summary}, {rd.interpretation}. The group without a hit is small. [Census](registry_census.csv) · [Subtype and source](registry_mix.csv) · [Annual composition](registry_year_mix.csv) · [Registry decisions](registry_calls.csv) · [Recall differences](registry_recall_differences.csv).

## Can the AP result transfer?

Changing decisions leaves ranking unchanged. The primary development comparison is augmented minus unaugmented Villar on the same parents. These additional screens are descriptive. Deletion columns show the smallest and largest paired differences after one parent is dropped.

{md(ap[["scope","N","Ibc","prevalence","summary","valid","deletion_min","deletion_max"]].round(5))}

Only the full development interval excludes zero. Both restricted differences are inconclusive and change sign under single deletions. Strict removes remaining registry hits from the matched set, changing prevalence. Comparing AP levels across those populations cannot isolate a label error. [Ranking estimates](registry_AP.csv).

The lock census has {receipt["Ibc"]} Ibc. For scale alone, a hypothetical {middle.illustration_only} would still span a broad interval. This illustrates the resolution of the recall estimate. It provides no forecast of test performance or power for AP. [All possible Wilson intervals](recall_resolution.csv).

**Binding decision for any future authorized test** — one pass, one primary paired raw AP difference against unaugmented Villar on the original population. A 95% interval touching or crossing zero means inconclusive. Undefined estimates or fewer than 1,000 valid draws also mean inconclusive. A wholly negative interval means lower AP. Only a strictly positive lower bound supports improvement. Flag any change of sign after single deletions. Report registry-stratified recall, source and subtype counts and the strict exclusion sensitivity from the same cached predictions. Precision and discrimination cannot be interpreted within a positives-only stratum. No subgroup result can reverse the main verdict. No further fitting, threshold changes, added cases or reruns. H and B remain descriptive comparisons on common support.

## Verification and gate status

- [Unit tests](unit_tests.txt) passed all {n_tests} checks. [Threshold verification](recall_verification.csv) enumerated score levels and verified decisions and Wilson intervals. A [second calculation](recall_bootstrap_check.csv) using direct parent resampling reproduced {len(direct)} paired estimates and intervals to a maximum absolute difference of {direct.max_abs_difference.max():.3g}. These are self-checks.
- All {len(pins)} [configuration, code, prediction and model hashes](recall_pins.csv) matched on disk and in Git.
- [Original development replay](dev_reproduction.json) matched {clean["outputs"]} outputs. [Amendment replay](amendment_reproduction.json) matched {repeat["outputs"]} outputs starting from the saved development scores and partition. Both verify deterministic reproduction. Neither is an independent scientific validation.
- The original configuration SHA-256 is `{OLD_SHA}`. The candidate SHA-256 is **`{sha}`**. [Hash receipt](../preregistration/recall_candidate.sha256).
- The test IDs and sealed photometry have not been read by this workflow since creation. No final predictions exist. The candidate requires a fresh G7 GO. The proposed use is a one-time retrospective scientific comparison. Operational use would require evidence of acceptable workload, especially on records without successful fits.
""")
    print(sha,budget)

if __name__=="__main__":
    with run(6,"6.7e-review",AMENDMENT):render()
