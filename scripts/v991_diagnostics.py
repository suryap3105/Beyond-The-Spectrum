"""Frozen forecast reproduction, coverage, reliability and conditional frontiers."""
import numpy as np
import pandas as pd

from v98_frontier import frontier
from v99_protocol import V98
from v991_common import CL, OLD, bind_inputs, measures, write
from v991_stats import differences


def tables(frames, folder):
    scores, curves, confusion, reliability = [], [], [], []
    for (population, arm), t in frames.items():
        if t.parent.duplicated().any() or not np.allclose(t[CL].sum(axis=1), 1):
            raise ValueError("Forecast identity or normalization failed")
        keys = dict(population=population, arm=arm)
        scores.append(dict(**keys, **measures(t)))
        g = t.groupby(["truth","subtype","decision"], dropna=False).size().rename("parents").reset_index()
        confusion.append(g.assign(**keys))
        for family in ("all","Ia","II"):
            part = t if family == "all" else t[t.truth.isin([family,"Ibc"])]
            s = part.Ibc if family == "all" else part.Ibc/(part.Ibc+part[family]).clip(1e-12)
            curves.append(frontier(part.truth.eq("Ibc"), s).assign(boundary=family, **keys))
        for cls in CL:
            bins = np.minimum((t[cls]*10).astype(int), 9)
            for k, part in t.groupby(bins):
                reliability.append(dict(**keys, family=cls, bin=int(k), parents=len(part),
                    mean_prediction=part[cls].mean(), observed_fraction=part.truth.eq(cls).mean()))
    scores = pd.DataFrame(scores)
    write(scores, folder+"/metrics.csv")
    write(pd.concat(curves), folder+"/boundary_curves.csv.gz")
    counts = pd.concat(confusion)
    write(counts, folder+"/subtype_confusion.csv")
    write(counts.groupby(["population","arm","truth","decision"]).parents.sum().reset_index(),
          folder+"/class_confusion.csv")
    write(pd.DataFrame(reliability), folder+"/reliability.csv")
    return scores


def frozen():
    bind_inputs()
    chron = pd.read_csv(OLD/"chronology/selected.csv.gz")
    later = pd.read_csv(OLD/"sealed/future.csv.gz")
    labels = pd.read_csv(V98/"independent_evaluation/labels.csv").rename(columns={"type":"subtype"})
    later = later.merge(labels[["object_id","parent","truth","subtype"]], on=["object_id","parent"],
                        how="left", validate="one_to_one", indicator=True)
    if not later._merge.eq("both").all():
        raise ValueError("Incomplete later truth manifest")
    known = later.truth.isin(CL)
    det = later.Q_D & later.redshift.gt(0)
    union = later.Q_U & later.redshift.gt(0)
    coverage = []
    frames = {}
    for name, mask in (("later Q_D",det),("later Q_U",union),("later enrolled",np.ones(len(later),bool)),
                       ("union only",union & ~det)):
        for group, g in (("all enrolled",later[mask]),("primary truth",later[mask & known]),
                         ("other or missing truth",later[mask & ~known])):
            coverage.append(dict(population=name, truth_scope=group, parents=len(g), supported=int(g.S_m.sum()),
                abstained=int((~g.S_m).sum()), Ibc=int(g.truth.eq("Ibc").sum()),
                Ibc_called=int((g.truth.eq("Ibc") & g.decision.eq("Ibc")).sum())))
        if name != "union only":
            frames[name,"V9.9"] = later[mask & known].assign(fold=-1)
    write(pd.DataFrame(coverage), "frozen/coverage.csv")
    frames["chronological","V9.9"] = chron
    for population, reference, folds in (("chronological",chron,range(10)),
                                          ("later Q_D",frames["later Q_D","V9.9"],[-1])):
        ids = reference[["object_id","parent","truth","subtype","fold"]]
        for name, template in (("V9.8","selected_full_{}"),("SP_R8","three_full_{}_SP_R8")):
            base = pd.concat([pd.read_csv(V98/"sealed_forecasts"/(template.format(i)+".csv.gz")) for i in folds])
            m = ids.merge(base[["object_id","parent",*CL,"decision"]], how="left",
                          on=["parent","object_id"], validate="one_to_one")
            if m[CL].isna().any().any():
                raise ValueError("Unmatched frozen forecast")
            frames[population,name] = m
    metrics = tables(frames, "frozen")
    old = pd.read_csv(OLD/"diagnostics/metrics.csv").set_index(["sample","model"])
    for row in metrics.to_dict("records"):
        name = row["arm"]
        ref = old.loc[row["population"], name if name=="V9.9" else name+" frozen"]
        for key in ("TP","FP","AP","low","AP_083","balanced_loss","log_loss","macro_F1","precision_083"):
            if not np.isclose(row[key], ref[key], atol=1e-12, rtol=0, equal_nan=True):
                raise ValueError("Published forecast metric mismatch: "+key)
    secondary = pd.read_csv(OLD/"secondary/forecasts.csv.gz")
    se, paired = {}, []
    for pop, ref in (("chronological",chron),("later Q_D",frames["later Q_D","V9.9"])):
        base = ref.copy()
        base.loc[base.subtype.eq("SN IIb"),"truth"] = "Ibc"
        trial = secondary[secondary["sample"].eq(pop)].copy()
        if pop == "later Q_D":
            trial["fold"] = -1
        se[pop,"fixed primary, inclusive truth"] = base
        se[pop,"inclusive refit"] = trial
        paired.append(dict(population=pop, IIb=int(trial.subtype.eq("SN IIb").sum()), **differences(trial,base)))
    tables(se, "secondary")
    write(pd.DataFrame(paired), "secondary/paired.csv")


if __name__ == "__main__":
    frozen()
