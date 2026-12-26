"""Check or seal the study, including protected identities and route-specific weights."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from v98_protocol import jsonfile, sha
from v99_temporal_split import schedule
from v991_common import CL, OLD, OUT, PROTOCOL, bind_inputs, check_roles, measures, verify_frozen, write
from v991_fit import ARMS, GAMMAS, extras
from v991_identity import excluded
from v991_intake import extended


def check_manifest(path):
    for name, expected in json.loads(path.read_text()).items():
        if sha(name) != expected:
            raise ValueError("Changed sealed dependency: " + name)


def audit_training():
    D = extended()
    h = D.h
    bset = schedule(h)
    check_roles(h,bset)
    counts, subtypes = [], []
    for b in bset[:8]:
        for name, arm in ARMS.items():
            if arm.strength:
                continue
            stem = "D2_acquired" if name == "D2" else name
            weight = pd.read_csv(OUT/f"weights/{b['fold']}_{stem}.csv.gz")
            priors = pd.read_csv(OUT/f"priors/{b['fold']}_{stem}.csv").set_index("route")
            extra, _ = extras(h,b,arm.groups)
            train = np.r_[b["train"], extra]
            if len(extra) and excluded(h.iloc[extra]).any():
                raise ValueError("Protected augmentation parent")
            for route, rows in weight.groupby("route"):
                ix = train[np.isfinite(D.post[train,0,0])] if route=="main" else train
                if rows.parent.tolist()!=h.iloc[ix].parent.tolist() or rows.parent.duplicated().any():
                    raise ValueError("Weight ledger does not match fitted parents")
                total = rows.groupby("truth").total_weight.sum().reindex(CL)
                if not np.allclose(total/total.sum(),priors.loc[route,CL].to_numpy(float)):
                    raise ValueError("Effective prior differs from deposited parent totals")
                if name in GAMMAS and route == "main":
                    if not (rows.rows==11).all() or not priors.loc[route,"native_weight_verified"]:
                        raise ValueError("Incorrect weighted learner")
                    freq = rows.truth.map(rows.truth.value_counts()).astype(float)
                    expected = freq**-GAMMAS[name]
                    if not np.allclose(expected/expected.mean(),rows.total_weight):
                        raise ValueError("Incorrect class-weight exponent")
                counts.append(dict(fold=b["fold"],arm=name,route=route,parents=len(rows),rows=rows.rows.sum(),
                    weight=rows.total_weight.sum(),extras=rows.object_id.isin(h.index[extra]).sum(),
                    **dict(zip(CL,total/total.sum()))))
                if len(extra):
                    g = rows[rows.object_id.isin(h.index[extra])].groupby(["sample","subtype"]).size()
                    subtypes.append(g.rename("parents").reset_index().assign(fold=b["fold"],arm=name,route=route))
    write(pd.DataFrame(counts),"historical/training_priors.csv")
    write(pd.concat(subtypes),"historical/augmentation_counts.csv")
    combinations = []
    for path in sorted((OUT/"trials").glob("*_D5_*.csv.gz")):
        fold, arm = path.name.removesuffix(".csv.gz").split("_",1)
        b = bset[int(fold)]
        groups = tuple(arm.split("_")[1:])
        extra, _ = extras(h,b,groups)
        parents = pd.read_csv(OUT/"weights"/path.name)
        expected = h.iloc[np.r_[b["train"],extra]].parent.tolist()
        if parents.loc[parents.route.eq("physical"),"parent"].tolist()!=expected:
            raise ValueError("Conditional augmentation membership differs")
        trial = pd.read_csv(path)
        control = pd.read_csv(OUT/f"trials/{fold}_F0.csv.gz")
        if not trial.object_id.equals(control.object_id):
            raise ValueError("Conditional combination assessment mismatch")
        m, base = measures(trial), measures(control)
        combinations.append(dict(fold=fold,arm=arm,extra_parents=len(extra),**m,
                                 delta_AP=m["AP"]-base["AP"],delta_pAUC02=m["pAUC02"]-base["pAUC02"]))
    if combinations:
        trace = pd.read_csv(OUT/"historical/admission.csv")
        for row in trace[trace.arm.str.startswith("D5_")].itertuples():
            singles = trace[trace.outer.eq(row.outer)].set_index("arm")
            if not all(singles.at[g,"admissible"] for g in row.arm.split("_")[1:]):
                raise ValueError("Combination contains a rejected group")
        write(pd.DataFrame(combinations),"historical/conditional_combinations.csv")
    original = h[h["sample"].isin(["development","acquired","supplement","expansion"]) & h.Q_D & h.redshift.gt(0)]
    original = original[original.index.isin(pd.read_csv(OLD/"lineage/parents.csv").object_id)].copy()
    original["protected"] = excluded(original)
    write(original.reset_index()[["object_id","parent","sample","subtype","protected"]],
          "acquisition/historical_identity_audit.csv.gz")


def research_replay():
    from predict_ztf_v99 import classify
    path = OUT/"research_fit"
    check_manifest(path/"forecast_seal.json")
    read = lambda name: pd.read_csv(OLD/"verification"/name,float_precision="round_trip")
    observed = classify(read("replay_detections.csv.gz"), read("replay_hosts.csv"),
                        read("replay_forced.csv.gz"), path/"model.joblib").set_index("object_id")
    saved = pd.read_csv(path/"later_forecasts.csv.gz",float_precision="round_trip").set_index("object_id").loc[observed.index]
    keys = ["route","decision","Q_D","Q_U","S_m"]
    error = (observed[CL]-saved[CL]).abs().to_numpy().max()
    if not observed[keys].eq(saved[keys]).all().all() or error>2e-6:
        raise ValueError("Raw-input replay failed")
    return dict(raw_parents=len(observed),max_probability_error=float(error))


def main(action):
    default = Path("results/phase_v991")
    if action == "source":
        check_manifest(default/"artifact_sha256.json")
        return
    if action == "check":
        check_manifest(OUT/"artifact_sha256.json")
        check_manifest(OLD/"deployment/forecast_seal.json")
        check_manifest(OLD/"deployment/input_seal.json")
        print(research_replay(), flush=True)
        return
    bind_inputs()
    verify_frozen()
    audit_training()
    info = research_replay()
    from v991_report import report
    report()
    paths = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="artifact_sha256.json")
    deps = [PROTOCOL,*Path("scripts").glob("v991_*.py"),Path("scripts/run_ztf_v991.py"),
            Path("results/phase_v96/identity_records.csv.gz"), Path("results/phase_v6/yse_screen.csv.gz"),
            Path("results/phase_v98/acquisition/host_associations.csv.gz"), OLD/"secondary/forecasts.csv.gz",
            OLD/"controls/fixed_parent_forecasts.csv.gz",OLD/"deployment/input_seal.json",
            OLD/"deployment/forecast_seal.json",Path("results/phase_v98/forecast_sha256.json"),
            Path("results/phase_v98/independent_evaluation/labels.csv")]
    from importlib.metadata import version
    import lightgbm
    jsonfile(OUT/"verification.json", dict(**info,python=sys.version.split()[0],lightgbm=lightgbm.__version__,
        versions={k:version(k) for k in ["numpy","pandas","scikit-learn","scipy","joblib","astropy","dynesty"]},
        frozen_model=sha(OLD/"deployment/model.joblib"),chronological_roles_verified=9,
        augmentation_identities_verified=True, native_weights_verified=True,
        raw_frozen_replay="frozen_replay/verification/v99.json"))
    paths.append(OUT/"verification.json")
    jsonfile(OUT/"artifact_sha256.json",{str(p):sha(p) for p in set(paths+deps)},immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["source","check","finish"])
    main(parser.parse_args().action)
