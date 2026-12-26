"""Reconstruct legacy scores only and label all previously reported precision figures."""
from frozen import *
from outcomes import estimates,compare
from rotations import generate,aggregate,recipe
from reconcile import report

def report_scores(folder):
    from history5 import raw
    from lib4 import cohort
    hist,old=raw()
    later,recent=cohort()
    m=pd.concat([old[["ebv","trigger"]],later[["ebv","trigger"]]])
    per=generate(m,{**hist,**recent})
    pred=aggregate(per,m.index,recipe())
    assert len(m)==2146
    results=[]
    legacy=load(STATE/"n8_snapshot.json")["original_cutoffs"]
    for tag,z,filename in zip(["five","single"],pred,["scores.csv","single_rotation.csv"]):
        ref=pd.read_csv(BASE/"predictions"/filename,float_precision="round_trip").set_index("oid").loc[m.index]
        for arm in "ABCD":
            err=float((z[arm]-ref[arm]).abs().max())
            diff=sum(sum((z[arm]>k)!=(ref[arm]>k)) for k in legacy[arm].values())
            assert err<1e-6 and diff==0
            results.append(dict(arm=arm,aggregation=tag,parents=len(m),maximum_difference=err,changed_decisions=diff))
    return results

def report_precision(folder):
    cases=[]
    example=estimates(33,100,28,2200)
    csv(folder/"planning_example.csv",[example])
    df=pd.read_csv(RES/"operating_points.csv")
    for t in df.itertuples():
        r=estimates(t.TP,t.positive,t.FP,t.negative)
        np.testing.assert_allclose(r["standardized_precision_083"],t.PPV083,equal_nan=True)
        cases.append(dict(panel=t.panel,aggregation=t.aggregation,arm=t.model,budget=t.budget,**r))
    csv(folder/"historical_intervals.csv",cases)
    write(folder/"precision.md",f"""# Precision and uncertainty

This example is planning arithmetic. The rows are hypothetical counts. They provide no new scientific evidence.

| Measure | Point estimate | 95% interval |
|---|---:|---:|
| Sensitivity, 33 / 100 | {example['sensitivity']:.2%} | {example['sensitivity_low']:.2%} to {example['sensitivity_high']:.2%} |
| False-positive rate, 28 / 2,200 | {example['FPR']:.2%} | {example['FPR_low']:.2%} to {example['FPR_high']:.2%} |
| Observed precision, 33 / 61 | {example['observed_precision']:.2%} | {example['observed_precision_low']:.2%} to {example['observed_precision_high']:.2%} |
| Standardized precision at 8.3% Ibc prevalence | {example['standardized_precision_083']:.2%} | {example['standardized_precision_083_low']:.2%} to {example['standardized_precision_083_high']:.2%} |

The example sample prevalence is {example['sample_prevalence']:.2%}. Observed precision uses its actual alert mix. Its interval treats the alerted group as a binomial sample and is descriptive under a fixed class composition. Standardized precision fixes prevalence at 8.3% and propagates uncertainty in sensitivity and FPR jointly. Intervals condition on the fitted model and thresholds, independent parents and complete labels. They exclude prevalence uncertainty.

**The precision criterion fails.** The point estimate reaches 70%, but the conservative lower bound is {example['standardized_precision_083_low']:.2%}. The one-sided 95% FPR upper limit is {example['FPR_upper95']:.2%}. These four counts alone cannot determine paired gains, subtype transfer or cohort eligibility.

[All 84 historical operating points with both precision definitions](historical_intervals.csv)""")

def replay():
    from tempfile import TemporaryDirectory
    verify_snapshot()
    with TemporaryDirectory() as work:
        folder=Path(work)
        results=report_scores(folder)
        report(folder)
        report_precision(folder)
        csv(folder/"rotation_replay.csv",results)
        dump(folder/"scoring_contract.json",recipe())
        for path in folder.iterdir():
            saved=HERE/"evidence"/path.name
            if path.name=="rotation_replay.csv":
                pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(saved),atol=1e-8,rtol=0)
            else:
                insist(sha(path)==sha(saved),"Changed evidence "+path.name)
    print("Replayed 2,146 historical parents, 8 score paths and 84 operating points. Zero changed decisions.")

if __name__=="__main__":
    replay()
