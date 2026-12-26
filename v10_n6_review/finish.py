"""Independently verify a repair run and record its comparison and transfer checks."""
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score

import audit
import sensitivity
from audit import CAPS, ROOT, N5, N6, SCREENS, events, top, changes, precision, upper
from features import FEATURES

HERE = Path(__file__).resolve().parent
FIELDS = ["TP","FP","gained","lost","fp_added","fp_removed"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check_hashes(seal):
    data = json.loads(seal.read_text())
    for key,val in data.get("files",data).items():
        assert digest(ROOT/key)==val,key


def compare_table(expected, path):
    # CSV has no fixed integer width. Keep exact integer, boolean and string checks.
    def normalized(frame):
        return frame.astype({col:"int64" for col in frame.select_dtypes("integer")})
    pd.testing.assert_frame_equal(normalized(expected), normalized(pd.read_csv(path)),
                                  rtol=1e-10,atol=1e-11)


def check_inputs(folder):
    for lock in [folder/"fit_protocol.json",folder/"prescore.json",N6.parent/"record.json",N6/"baseline.json"]:
        check_hashes(lock)
    for file in ("partitions.csv","dense_parents.csv","sample_indices.csv.gz"):
        assert digest(folder/file)==digest(N6/file)
    x = events(folder/"static_inputs.csv.gz")
    prev = events(N6/"static_inputs.csv.gz")
    pd.testing.assert_frame_equal(x.drop(columns=FEATURES),prev.drop(columns=FEATURES))
    changeset = pd.read_csv(folder/"removed_declines.csv")
    assert changeset.gap_days.gt(8).all() and not changeset.duplicated(["oid","feature"]).any()
    for key in FEATURES:
        masked = changeset.loc[changeset.feature.eq(key),"oid"]
        prev.loc[masked,key] = np.nan
    pd.testing.assert_frame_equal(prev,x)
    res = events(folder/"residual_inputs.csv.gz")
    assert np.array_equal(res.missing_dm15,x.loc[res.index,"r_dm15"].isna())
    assert np.array_equal(events(folder/"case_review.csv").r_dm15.notna(),
                          x.loc[events(folder/"case_review.csv").index,"r_dm15"].notna())
    print("Verified hashes and feature changes",len(changeset),"measurements",changeset.oid.nunique(),"parents")
    print("Distinct affected parents",changeset.groupby("role").oid.nunique().to_dict())


def operating_points(panels,neg_ids,mean,source,single=False):
    rows,transitions = [], []
    names = ["H","nested","rank_fusion","half_balanced","balanced","guard","half_rank_fusion"]
    for panel,q in panels.items():
        if single and panel=="OOF":
            continue
        y = q.truth.eq("Ibc").to_numpy()
        ordinary = q.branch.isin(["Ib","Ic"]).to_numpy()
        e = mean.loc[q.index]
        cuts = mean.loc[neg_ids]
        a,b = (e[SCREENS] > cuts[SCREENS].max()).to_numpy().T
        for rule in ["matched","fixed","native"]:
            if rule=="native" and panel!="OOF":
                continue
            for budget in CAPS if rule != "native" else [0]:
                neg = e.loc[~y] if rule=="matched" else cuts
                cap = len(neg)*budget//1410
                ref = q.H_native.to_numpy() if rule=="native" else top(e.H,neg.H,cap)
                calls = {"H":ref}
                if rule != "native":
                    calls.update({k:top(e[k],neg[k],cap) for k in names[1:]})
                calls.update(screen_balanced=ref|a,screen_half_rank=ref|b,union=ref|a|b)
                for method,flag in calls.items():
                    idx = dict(source=source,panel=panel,rule=rule,budget=budget,method=method)
                    r = dict(zip(FIELDS,changes(y,flag,ref)))
                    tp,fp = r["TP"],r["FP"]
                    allowance = sum(~y)*budget//1410 if budget else sum(ref & ~y)
                    rows.append(dict(**idx,**r,allowed_FP=allowance,within_budget=fp<=allowance,
                                     all_H_alerts_retained=not (r["lost"] or r["fp_removed"]),
                                     ordinary_TP=sum(flag & ordinary),ordinary_total=sum(ordinary),
                                     Ibc=sum(y),negatives=sum(~y),recall=tp/sum(y),fpr=fp/sum(~y),
                                     precision083=precision(tp,fp,sum(y),sum(~y)),upper95=upper(fp,sum(~y))))
                    for i in np.flatnonzero(flag!=ref):
                        transitions.append(dict(**idx,oid=q.index[i],parent=q.parent.iloc[i],truth=q.truth.iloc[i],
                                                action="added" if flag[i] else "lost"))
    return pd.DataFrame(rows),pd.DataFrame(transitions)


def validate(folder):
    check_inputs(folder)
    panels,neg_ids,extras = audit.population()
    raw = pd.read_csv(folder/"scores.csv.gz")
    assert len(raw)==20*3611 and raw.seed.nunique()==20 and not raw.duplicated(["seed","oid"]).any()
    mean = raw.groupby("oid").mean(numeric_only=True)
    old = events(N6/"calibrated.csv.gz")
    np.testing.assert_allclose(mean.H,old.loc[mean.index,"H"],atol=1e-10)
    audit.comparisons(panels,neg_ids,mean,folder)
    audit.screens(panels,neg_ids,mean,raw,extras,folder)
    comp = pd.read_csv(folder/"comparison.csv")
    for row in comp.query("rule=='rank' and budget==32").itertuples():
        q = panels[row.panel]
        y = q.truth.eq("Ibc")
        v = mean.loc[q.index,row.method]
        np.testing.assert_allclose([row.AUC,row.AP],[roc_auc_score(y,v),average_precision_score(y,v)])
    single_raw = pd.read_csv(folder/"single_rotation_scores.csv.gz")
    single = single_raw.groupby("oid").mean(numeric_only=True)
    rot = events(folder/"external_rotations.csv").rotation.loc[single.index]
    p = pd.concat([pd.read_csv(N5/"historical_H.csv.gz"),pd.read_csv(ROOT/"v10_n4/results/H_external.csv.gz")])
    h = p.pivot(index="oid",columns="rotation",values="Ibc").loc[single.index]
    expected = logit(h.clip(.0001,.9999)).fillna(-12).to_numpy()[np.arange(len(rot)),rot]
    assert single_raw.groupby("oid").size().eq(20).all() and len(single)==2146
    np.testing.assert_allclose(expected,single.H,atol=1e-10)
    aligned = mean.copy()
    aligned.loc[single.index,single.columns] = single
    all_rows = [operating_points(panels,neg_ids,old,"archived"),
                operating_points(panels,neg_ids,mean,"repaired"),
                operating_points(panels,neg_ids,aligned,"one_rotation",True)]
    summary,changeset = [pd.concat(t,ignore_index=True) for t in zip(*all_rows)]
    # The union can spend more than the reference cap. Never call these equal-cost gains.
    u = summary.query("source=='repaired' and method=='union' and panel=='OOF'").set_index(["rule","budget"])
    assert not u.loc["matched","within_budget"].any()
    print("OOF union against matched H", u.loc["matched",["TP","FP","allowed_FP","within_budget"]])
    check = changeset.query("source=='repaired' and method=='union' and panel=='OOF' and rule=='matched' and budget==32")
    print("Union changes",check[["parent","truth","action"]].to_dict("records"))
    boot = pd.read_csv(folder/"residual_bootstrap.csv.gz")
    ci = pd.read_csv(folder/"residual_intervals.csv").set_index(["method","budget"])
    for key,g in boot.groupby(["method","budget"]):
        assert g.draw.nunique()==len(g)==2000
        np.testing.assert_allclose(g.change.quantile([.025,.975]),ci.loc[key,["lower","upper"]])
    print("Matched-parent external rotation and bootstrap checks passed")
    sensitivity.sensitivity(folder)
    print("Ibc subgroup of 41 additional historical events",extras.branch.value_counts().to_dict())
    print("Changes vs N5 at the binding cap")
    dev = panels["OOF"]
    y = dev.truth.eq("Ibc").to_numpy()
    s = mean.loc[dev.index]
    h = top(s.H,s.H[~y],18)
    u = h | (s[SCREENS]>mean.loc[neg_ids,SCREENS].max()).any(axis=1).to_numpy()
    print("recovered",list(dev.parent[u & y & ~dev.alert]),"lost",list(dev.parent[~u & y & dev.alert]))
    print("No H or V11 change. No independent qualification.")
    gates = comp.loc[comp.panel.isin(["OOF","chronological"]) & comp.rule.isin(["fixed","rank"]),
                     ["panel","method","rule","budget","TP","FP","net","lost","deltaFP","FPR",
                      "upper95","recall","precision083","paired_p"]].copy()
    gates["gain_without_loss_or_more_fp"] = (gates.net>0) & (gates.lost==0) & (gates.deltaFP<=0)
    gates["within_budget"] = gates.FPR <= gates.budget/1410
    gates["upper_within_budget_fixed_only"] = (gates.upper95 <= gates.budget/1410).where(gates.rule.eq("fixed"))
    gates["recall_and_precision"] = (gates.recall >= 50/83) & (gates.precision083 >= .70)
    gates["all_eight_count_checks"] = gates.groupby("method").gain_without_loss_or_more_fp.transform("all")
    assert not gates.all_eight_count_checks.any()
    return summary,changeset,gates.reset_index(drop=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    dest = (HERE/"runs"/args.run_id).resolve()
    assert dest.parent==HERE/"runs" and dest.is_dir()
    record = dest/"record.json"
    if args.record:
        if record.exists():
            raise FileExistsError(record)
    else:
        check_hashes(record)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summary,moves,gates = validate(dest)
    data = {"operating_points.csv":summary,"transitions.csv":moves,"count_gates.csv":gates}
    if args.record:
        for name,frame in data.items():
            if not (dest/name).exists():
                frame.to_csv(dest/name,index=False,mode="x")
            compare_table(frame,dest/name)
        with (dest/"checks.txt").open("x",encoding="utf8") as f:
            f.write(buf.getvalue())
        files = [*HERE.glob("*.py"),HERE/"correction.md",*dest.glob("*"),N6.parent/"record.json"]
        with record.open("x") as f:
            json.dump(dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)},
                           decision="H unchanged, V11 closed",python=os.sys.version,
                           versions={k:metadata.version(k) for k in json.loads((N6.parent/"record.json").read_text())["packages"]}),f,indent=2)
    else:
        for name,frame in data.items():
            compare_table(frame,dest/name)
    print(buf.getvalue())
    print("Verified",dest)


if __name__=="__main__":
    main()
