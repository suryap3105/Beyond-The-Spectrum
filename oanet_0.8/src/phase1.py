from common import *
from metrics import prop
import pandas as pd, numpy as np

def load():
    read=lambda name:pd.read_csv(ARCH/f"data/{name}_manifest.csv",float_precision="round_trip").set_index("oid",verify_integrity=True)
    return read("development"),read("chronological"),read("training")

def overlap():
    dev,late,t=load()
    p=pd.read_csv(OLD/"screen.csv").query("status=='included'").set_index("oid",verify_integrity=True)
    def norm(x):
        return x.str.lower().str.replace("[^a-z0-9]","",regex=True).str.replace("^(?:sn|at)(?=[12][0-9]{3})","",regex=True)
    a=p[["parent","truth"]].copy()
    parts=pd.read_csv(N6/"partitions.csv").set_index("oid")
    b=t.loc[parts.index[parts.role.eq("crossfit")]]
    groups={"development":dev,"later":late,"H_train":t[t[[f"H{i}" for i in range(5)]].eq("train").any(axis=1)],
            "B_dense":t[t.quality & t.role.eq("crossfit")],"B_offset":b,"any_training_manifest":t}
    for name,q in groups.items():
        a[name+"_id"]=p.index.isin(q.index)
        a[name+"_parent"]=norm(p.parent).isin(norm(q.parent))
        a[name]=a[name+"_id"]|a[name+"_parent"]
    assert len(p)==540 and late.loc[p.index].truth.equals(p.truth) and late.loc[p.index].parent.equals(p.parent)
    save(a,"overlap_ids.csv",True)
    summary=pd.DataFrame([dict(source=k,records=len(q),by_id=a[k+"_id"].sum(),by_parent=a[k+"_parent"].sum(),either=a[k].sum()) for k,q in groups.items()])
    save(summary,"overlap.csv")
    print(summary.to_string(index=False))

def reconcile():
    d,l,_=load()
    z=pd.read_csv(ARCH/"predictions/scores.csv",float_precision="round_trip").set_index("oid")
    p=pd.read_csv(OLD/"events.csv",float_precision="round_trip").query("condition=='pipeline'").set_index("oid")
    cuts=json.loads((ARCH/"configuration/thresholds.json").read_text())
    rows=[]
    for code,arm in zip("AB","HB"):
        cut=cuts[code]["binding"]
        assert (z.loc[p.index,code]>cut).equals(p[arm+"_call"])
        assert np.allclose(z.loc[p.index,code],p[arm],rtol=0,atol=1e-6)
        for key,g in [("development",d),("later",l),("phase subset",l.loc[p.index]),("excluded later",l.drop(p.index))]:
            call=z.loc[g.index,code]>cut
            y=g.truth.eq("Ibc")
            rows.append(dict(panel=key,arm=arm,N=len(g),cut=cut,detected=(call&y).sum(),Ibc=y.sum(),
                       recall=prop(int((call&y).sum()),int(y.sum())),false_calls=(call&~y).sum()))
    save(pd.DataFrame(rows),"selection.csv")
    print(pd.DataFrame(rows).to_string(index=False))

def gates():
    # Observe local diagnostics on return without altering the historical fitter.
    sys.path.insert(0,str(P/"observation_aware_v07_3"))
    import benchmark, phase
    rows=[]
    def capture(frame,event,arg):
        if event=="return" and frame.f_code is phase.fit.__code__ and arg is not None:
            v=frame.f_locals
            t,sn,good=v["t"],v["sn"],v["good"]
            r=arg[0]
            z=dict(status=r["status"],few_visits=len(t)<8,weak_peak=max(sn)<5,too_few_sn3=len(good)<3,
                   short_span=t[-2]-t[1]<2 if len(t)>2 else None)
            if r["status"]!="SPARSE":
                z.update(edge=not v["valid"][0],few_draws=len(v["v"])<.60*v["draws"],reference_misfit=v["single"]>3,
                         pooled_misfit=v["pooled"]>3)
            rows.append(z)
    sys.setprofile(capture)
    try:
        benchmark.build(ROOT/"runs/tmp/replayed")
    finally:
        sys.setprofile(None)
    prior=pd.read_csv(PREV/"benchmark/trials.csv")
    replay=pd.read_csv(ROOT/"runs/tmp/replayed/benchmark/trials.csv")
    audit=pd.DataFrame(rows)
    assert prior[["name","mode","family","method","status"]].equals(replay[["name","mode","family","method","status"]])
    assert len(audit)==352 and audit.status.equals(prior.status)
    full=prior[["name","mode","family","method"]].join(audit)
    save(full,"acceptance_trials.csv")
    summary=pd.DataFrame([dict(check=k,evaluable=audit[k].count(),failures=audit[k].eq(True).sum()) for k in audit.columns[1:]])
    save(summary,"acceptance_checks.csv")
    gp=pd.read_csv(PREV/"benchmark/posthoc_gp.csv")
    save(pd.crosstab(gp["mode"],gp.status),"gp_outcomes.csv",True)
    print(audit.status.value_counts(),summary,gp.status.value_counts(),sep="\n")

def labels():
    d,l,t=load()
    all_early=pd.read_csv(P/"v101s/results/joint_parents.csv").set_index("object_id")
    extra=pd.read_csv(P/"v10_nppp/results/sensitivity/panel.csv").set_index("oid").drop(l.index)
    recent=pd.read_csv(P/"v10_n4/results/outcomes.csv").set_index("oid")
    rows=[]
    for group,frame,raw in [("development",d,all_early.subtype),("other historical roles",t.drop(d.index),all_early.subtype),
                           ("later",l,l.type),("supplement",extra,extra.type),("other 2026",recent,recent.source_type)]:
        frame=frame[frame.truth.eq("Ibc")].copy()
        frame["literal"]=raw.reindex(frame.index).fillna("<missing>")
        frame["source"]=group
        rows.append(frame[["parent","source","literal","branch"]])
    raw=pd.concat(rows)
    assert raw.index.is_unique
    save(raw,"ibc_labels_ids.csv",True)
    tab=pd.crosstab(raw.literal,raw.source,margins=True)
    save(tab,"ibc_labels.csv",True)
    print(tab.to_string())
    def read(n):return pd.read_csv(OUT/(n+".csv"),float_precision="round_trip")
    statuses=read("acceptance_trials").status.value_counts()
    r=read("selection")
    cut=r.loc[r.arm=="H","cut"].iloc[0]
    write(OUT/"phase1_audit.md",f"""# Historical audit | Surya
## Exposure

{md(read('overlap'))}

The phase study reused the later panel. It provides a within-sample diagnostic only. H training is the union of manifest train roles across rotations. B uses cross-fit dense parents for its forest and sparse cross-fit parents for offsets. The final row also screens calibration and cutoff roles. The two keys are ZTF ID and normalized parent name. Shared hosts, references and unknown aliases remain possible. See [all parent IDs](overlap_ids.csv).

## Why recall differs

{md(r[['panel','arm','N','recall','false_calls']])}

All recall intervals use 95% Wilson limits. H applies the same strict threshold {cut:.15f} in both periods. The original three-family truth and both archived call vectors agree exactly on matched IDs. The matched phase study selects later r-band maxima within the observation window with usable fitted histories. It retains the only later detection and removes six other Ibc. The original development and later cohorts are disjoint. Selection changes the later denominator and cannot explain the entire transfer failure. Both later estimates rest on one detection.

The N7 score contract uses one held-out H rotation on development but a five-rotation mean later. N5 anchor5.py takes original sparse out-of-fold scores. N7 predict7.py later reconstructs the seven-visit policy without archival limits. B uses the repaired same-band interpolation. This is a shared score contract with different input histories and aggregation. The period effect is confounded with data construction. See N7 configuration/aggregation.json and N6 review/refit.py.

## Fit acceptance

The 352 planned trials were split and logistic fits. Exclusive first failures were {statuses.to_dict()}. Replaying the original code reproduced every recorded status. The overlapping checks below count a failure only where evaluable. The visit gates precede stability and fit diagnostics.

{md(read('acceptance_checks'))}

Separate post hoc GP attempts by cadence

{md(read('gp_outcomes'))}

Support failures reflect cadence. Large residual ratios on supported curves implicate rigid shapes, noise assumptions or both. A calibrated acceptance threshold cannot be inferred from only rejected profiles. These data do not isolate which component was miscalibrated. Drop additional GP fitting from 0.8. Preserve any native GP terms needed to reproduce historical B.

## Literal historical positives

{md(tab.reset_index())}

These are observed literals mapped to Ibc in the linked historical manifests, including ancillary panels shown separately. A missing or generic source type is not evidence of a specific subtype. [Raw ID and branch mapping](ibc_labels_ids.csv). The proposed 0.8 endpoint uses Ib, Ic, Ic-BL and Ib/c. Report Ibn, Icn and Ca-rich separately. Historical comparisons keep the original endpoint.
""")
if __name__=="__main__":
    for i,f in enumerate((overlap,reconcile,gates,labels),1):
        if len(sys.argv)==1 or str(i)==sys.argv[1]:
            with run(1,f"1.{i}"):
                f()
