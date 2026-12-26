"""Report observed leakage checks separately from downstream evidence."""
from work import *
def report(out):
    f=OUT/"leakage"
    s=read(f,"population")
    check=read(f,"checks")
    a=read(f,"associations").query("population=='matched'")
    g=read(f,"feature_groups").query("population=='matched'")
    require(check.passed.all() and json.loads((f/"run.json").read_text())["status"]=="ok","Leakage stop")
    p=a.pivot(index="feature",columns="axis",values="summary")
    cor=tab("Measurement|Peak year|Registry|Broker (Fink)|Ibc label|Spectrum link",
        [(name,*p.loc[name,["peak_year","registry_screen","source","y","spectrum_link"]]) for name in FEATURES])
    def levels(axis):
        x=g[g.axis.eq(axis)]
        return tab("Level|Parents / Ibc|Band|Count|Epochs|Span, days|Observed mag|Peak day",[
          (val,f"{z.N.iloc[0]} / {z.Ibc.iloc[0]}",b,*[z.loc[z.feature.eq(b+"_"+k),"summary"].iloc[0] for k in D["features"]])
          for val,z in x.groupby("level") for b in "gr"])
    meta=tab("Population|Parents / Ibc|Longest interval in days|Label source|Timestamp available|Linked spectrum",[
        (r.population,f"{r.N} / {r.Ibc}",f"{r.max_days:.6f}",r.label_sources,r.classified_times,r.spectrum_links) for r in s.itertuples()])

    text=f"""# R3 · Leakage audit before robustness results

**Surya** · 20 December 2026 UTC · [Preregistered audit](../../../preregistration/2026-12-20_R3_robustness.md)

**No direct leakage finding in the five additional measurements for the registered retrospective analysis.** All {len(check)} checks passed, including reconstruction for 4,666 development parents and the 90-day bound on 113,916 retained rows. No calendar date, post-window observation, metadata field or earlier validation label enters these summaries. This clears only the retrospective audit. The catalog peak defines episode eligibility and the starting observation may depend on this retrospective definition. There is no evidence here that such a trigger would be available in real time.

**Follow-up and selection are credible alternative explanations.** Across 397 matched parents (51 Ibc), r count decreases with season (ρ −0.227 [−0.325, −0.135]) and increases with registry exposure (+0.253 [0.160, 0.345]), Fink source (+0.221 [0.135, 0.303]) and the presence of a linked spectrum (+0.189 [0.089, 0.281]). The measurements may encode observing opportunity. These relationships alone cannot identify a causal link from a classification to later photometry. All classification timestamps are missing. A prospective or pre-spectroscopy claim would fail the timing requirement.


## What B actually reads

[Catalog construction](../../../src/fetch.py) · [Broker selection](../../../src/recover.py) · [Episode selection](../../../src/dataset.py) · [Retained calculations](../../../R2/experiment.py) · [Predictors](../../../R2/evidence/ladder/features_B.json)

Use one broker per parent. Existing ALeRCE coverage within the peak episode was preferred. Fink filled missing episodes, without the ALeRCE dubious flag. The original screen required positive clean g or r photometry near the catalog position, real-bogus at least 0.55, valid magnitude and error, signal-to-noise at least three, and deduplication by object, exposure and filter.

First restrict visits to −60 through +90 days around the historical BTS peak. Set the trigger to the earliest surviving detection across both bands. Retain only visits at elapsed days 0 through 90 inclusive. The sample also requires at least two nights, six detections, two in each band and detections bracketing the catalog peak. The trigger is **not necessarily the first detection ever recorded**. Neither the date of extraction nor the end of a season sets the feature deadline. The whole-season cap is a retrospective decision rule.

For each band independently, use the following measurements.

| Field suffix | Computation |
| --- | --- |
| detections | Count retained rows after exposure deduplication, before collapsing identical times. |
| epochs | Count unique observation times in that band. |
| observed_span | Latest minus earliest time within that band, in observer days. |
| brightest_mag | Median magnitude at each unique time, then the smallest of these medians. This is an observed magnitude. |
| brightest_day | Earliest time achieving that minimum minus the first retained time across g and r. A relative interval in observer days. |

The last three values require at least two distinct band times. Deleted training copies recompute the summaries and use the copy's own first retained time. No deleted exposure can extend the original window. Calendar year partitions validation folds. It is absent from the model matrix. An overall shift of all times by −730 or +731 days leaves B's added quantities invariant to numerical precision.

## Timing limits

{meta}

The historical labels are BTS reported types under an archived TNS agreement screen. The broker supplied photometry, not labels. The [corroboration code](../../../src/evidence.py) treats a spectrum link as a public inventory match in position, name and type. Neither this flag nor the class field is spectroscopic adjudication. No classification time is recorded. No detection can be certified as before or after classification from these records alone. Unobserved earlier detections, late follow-up or revised catalog values cannot be excluded. No preclassification or prospective claim is warranted.

## Associations in the matched population

The table shows Spearman correlations with 95% paired parent percentile intervals among 397 parents, 51 Ibc. Larger binary values indicate registry presence, Fink, the Ibc class and spectrum-link presence. The label source and classification-date availability are constant. Their correlations are undefined. These descriptions quantify association only. No relationship is used to select predictors or define any cut.

{cor}

The following tables give group means and 95% parent-bootstrap limits, without pooling the two filters. Counts and settings are exact. Groups with fewer than five positives are especially fragile. Magnitudes are brighter at smaller numbers.

### Peak calendar season

{levels("peak_year")}

### Registry exposure

{levels("registry_screen")}

### Photometry provider

{levels("source")}

### Reported label source

{levels("label_source")}

### Catalog class

{levels("family")}

### Spectrum inventory link

{levels("spectrum_link")}

[All rows by group and literal type including full development and separate 2019](../leakage/feature_groups.csv) · [All associations](../leakage/associations.csv) · [Fold boundaries](../leakage/folds.csv) · [Checks](../leakage/checks.csv)

The first scratch check mistakenly included time-varying magnitude among fields required to be constant within a parent. The check stopped at that assertion. It was corrected to use explicit metadata names before continuing the audit. No measurement, registered rule or saved development result changed.

"""
    write(out/"leakage.md",text)

def release():
    verify("leakage")
    f=OUT/"leakage"
    meta=json.loads((f/"run.json").read_text())
    for script in ["R3/leakage.py","R3/work.py"]:
        require(git("rev-parse",meta["commit"]+":"+script)==git("hash-object",script),"Different script")
    require(meta["sha256"]==PIN and meta["status"]=="ok","Wrong run")
    out=OUT/"lineage"
    out.mkdir(exist_ok=False)
    started=time.monotonic();stamp=utc()
    report(out)
    write(out/"run.json",json.dumps(dict(utc=stamp,commit=git("rev-parse","HEAD"),task="lineage",config=CFG,
         sha256=PIN,seed=SEED,status="ok",runtime_seconds=time.monotonic()-started),indent=2))
    result=f/"result.json"
    require(not result.exists(),"Existing decision")
    write(result,json.dumps(dict(status="pass",scope="retrospective only",classification_timing="unknown",
        risk="cadence, selection and differential follow-up",input=sha(DEV),script=sha("R3/leakage.py"),plan=PIN,
        report=sha(out/"leakage.md"),utc=utc()),indent=2))
if __name__=="__main__":release()
