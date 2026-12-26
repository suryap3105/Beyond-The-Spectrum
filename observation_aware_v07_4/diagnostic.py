"""Offline, retrospective peak-time intervention for OANet 0.7.4. Run in a fresh -I -B process."""
import os
import sys
import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "v10_n7_baseline"
BTS = ROOT / "v101_102e/sources/bts2025.gz"
EPOCHS = {"published": 0, "minus2": -2, "plus2": 2, "minus5": -5, "plus5": 5}
ARMS = {"A": "H", "B": "B"}
if not __debug__:
    raise RuntimeError("Assertions are required")
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def check_archive(base):
    """Verify the existing pin, including serialized estimators, before loading."""
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    lock = base / "verification/sha256_manifest.txt"
    assert digest(lock) == (ROOT / "v10_n8/baseline.sha256").read_text().strip()
    for line in lock.read_text().splitlines():
        expected, rel = line.split("  ", 1)
        assert digest(base / rel) == expected, rel


def copies(tmp):
    base = tmp / "baseline"
    check_archive(ARCHIVE)
    shutil.copytree(ARCHIVE, base)
    check_archive(base)
    # The H loader expects the original v104c names. Give it only copied estimators.
    for sub, glob in [("models", "fit*.joblib"), ("forecasts", "fold*.npz")]:
        dest = tmp / "v104c/results" / sub
        dest.mkdir(parents=True)
        for src in (base / "models/frozen_H").glob(glob):
            shutil.copyfile(src, dest / src.name)
        assert len(list(dest.iterdir())) == 5
    return base


def shifted_gp(tmp):
    """Use the native sampler with one hook in a temporary source copy."""
    source = (ROOT / "v10_n4/gp4.py").read_text(encoding="utf8")
    signature = "def curve(o,d,ebv,zz,K):"
    line = " peak=np.nanargmax(rv,axis=1)\n"
    assert source.count(signature) == source.count(line) == 1
    source = source.replace(signature, "def curve(o,d,ebv,zz,K,target=None):")
    source = source.replace(line, line + " if target is not None: peak=peak+(target-np.median(peak))\n")
    path = tmp / "phase_gp.py"
    path.write_text(source, encoding="utf8")
    spec = importlib.util.spec_from_file_location("phase_gp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def screen(m, catalog):
    assert m.index.is_unique and m.parent.is_unique
    b = catalog[~catalog.ZTFID.duplicated(keep=False)].set_index("ZTFID").reindex(m.index)
    name = b.IAUID.str.replace(r"^(?:SN|AT)\s*", "", regex=True).str.strip().str.lower()
    mjd = pd.to_numeric(b.peakt, errors="coerce") + 57999.5
    dt = mjd - m.trigger
    tests = [b.IAUID.isna(), name.ne(m.parent.str.lower()), b.peakfilt.ne("r"),
             ~np.isfinite(mjd), ~dt.between(0, 90)]
    reasons = ["missing_or_duplicate", "name_conflict", "other_filter", "missing_date", "outside_window"]
    return pd.DataFrame(dict(parent=m.parent, truth=m.truth, trigger=m.trigger, bts_name=b.IAUID,
                             peak_filter=b.peakfilt, bts_mjd=mjd, offset_days=dt,
                             status=np.select(tests, reasons, default="candidate")), index=m.index)


def metrics(truth, score, cut):
    y = np.asarray(truth == "Ibc")
    call = np.asarray(score > cut)
    assert np.isfinite(score).all() and y.any() and (~y).any()
    return dict(n=len(y), positive=y.sum(), negative=(~y).sum(), TP=(y & call).sum(),
                FP=(~y & call).sum(), recall=call[y].mean(), FPR=call[~y].mean(),
                AP=average_precision_score(y, score), pAUC=roc_auc_score(y, score, max_fpr=32/1410))


def differences(y, call, ref):
    return dict(TP_added=(y & call & ~ref).sum(), TP_lost=(y & ~call & ref).sum(),
                FP_added=(~y & call & ~ref).sum(), FP_removed=(~y & ~call & ref).sum(),
                changed=(call != ref).sum())


def summarize(events, cuts):
    rows, influence = [], []
    for arm, label in ARMS.items():
        cut = cuts[arm]["binding"]
        sets = {k: g.set_index("oid").sort_index() for k, g in events.groupby("condition")}
        ref = sets["pipeline"]
        truth = ref.truth
        for key in ["pipeline", *EPOCHS]:
            z = sets[key]
            assert z.truth.equals(truth) and z.index.is_unique
            s = z[label]
            row = metrics(truth, s, cut)
            for name in ("pipeline", "published"):
                orig = sets[name][label]
                d = differences(truth.eq("Ibc"), s > cut, orig > cut)
                row.update({k + "_vs_" + name: v for k, v in d.items()})
                other = metrics(truth, orig, cut)
                for k in ("AP", "recall", "FPR"):
                    row["delta_" + k + "_vs_" + name] = row[k] - other[k]
            row["score_changes"] = ((s - ref[label]).abs() > 1e-10).sum()
            rows.append(dict(arm=label, condition=key, cut=cut, **row))
        for oid in truth.index[truth.eq("Ibc")]:
            keep = truth.index != oid
            a, b = [metrics(truth[keep], sets[k][label][keep], cut) for k in ("pipeline", "published")]
            influence.append(dict(arm=label, omitted=oid, delta_recall=b["recall"] - a["recall"],
                                  delta_AP=b["AP"] - a["AP"]))
    return pd.DataFrame(rows), pd.DataFrame(influence)


def run(tmp):
    os.environ["NUMBA_CACHE_DIR"] = str(tmp / "numba")
    base = copies(tmp)
    sys.path.insert(0, str(ROOT / "v10_n8"))
    import inference as infer
    from history5 import raw
    import gp4
    if "models" in sys.modules and Path(sys.modules["models"].__file__).parent == ROOT / "v10_qml":
        del sys.modules["models"]
    sys.path.insert(0, str(ROOT / "v101_102j"))
    from base_j import G, F, TH, MAIN, B as policy
    import common
    import measure_c as mc
    assert F.frozen is common.frozen and G.pack is mc.pack
    common.root = tmp
    infer.BASE = base
    assert infer.frozen.__globals__["BASE"] == base and F.frozen.__globals__["root"] == tmp
    gp = shifted_gp(tmp)
    cuts = json.loads((base / "configuration/thresholds.json").read_text())
    read = lambda p: pd.read_csv(base / p, float_precision="round_trip").set_index("oid", verify_integrity=True)
    m = read("data/chronological_manifest.csv")
    dev = read("data/development_manifest.csv")
    ref = read("predictions/scores.csv")
    assert len(m) == 1143 and set(m.truth) == {"Ia", "II", "Ibc"}
    assert set(m.parent).isdisjoint(dev.parent)
    b = pd.read_csv(BTS, low_memory=False)
    audit = screen(m, b)
    print("Catalog match", audit.status.value_counts().to_dict(), flush=True)
    curves, original = raw()
    curves = {o: curves[o] for o in m.index}
    assert original.loc[m.index].truth.equals(m.truth)
    a, h = infer.raw_inputs(m[["ebv", "trigger"]], curves)
    pipeline = infer.frozen(a, h)[0]
    print("Unmodified pipeline replayed", flush=True)
    comparison = pd.read_csv(ROOT / "observation_aware_v07_3/results/comparison/arms.csv")
    historical = []
    for panel, pop, scores in [("development", dev, ref.loc[dev.index]), ("chronological", m, pipeline)]:
        for arm, label in ARMS.items():
            cut = cuts[arm]["binding"]
            score = scores[arm]
            old = ref.loc[pop.index, arm]
            assert score.index.equals(pop.index) and (score > cut).equals(old > cut)
            diff = (score - old).abs().max()
            assert diff < 1e-6
            values = metrics(pop.truth, score, cut)
            record = comparison.query("panel == @panel and model == @arm and aggregation == 'primary' and budget == 'binding'")
            assert len(record) == 1
            for field, val in values.items():
                np.testing.assert_allclose(val, record.iloc[0][field], atol=1.e-10, rtol=0)
            historical.append(dict(panel=panel, arm=label, cut=cut, **values,
                                   replay_max_error=diff if panel == "chronological" else np.nan))
    nuisance = pd.read_csv(ROOT / "v10_n4/results/nuisance.csv")
    zz = nuisance.z.to_numpy()
    K = nuisance[list(map(str, gp4.grid))].to_numpy()
    empty = np.empty((0, 3))
    features, colors, records = [], [], []
    candidates = audit.index[audit.status.eq("candidate")]
    for i, oid in enumerate(candidates):
        d, ebv = curves[oid], m.at[oid, "ebv"]
        sel = TH.choose(np.c_[d, np.zeros(len(d))], np.full(len(d), 30.), MAIN)[0]
        history = d[sel]
        assert history[0, 0] == d[0, 0]
        if not policy.usable(history) or h.loc[oid].isna().any():
            audit.at[oid, "status"] = "no_H"
            continue
        profile = mc.profile(history, empty, ebv)
        native = gp.curve(oid, d, ebv, zz, K)
        if not np.isfinite(profile[1, 2]) or not np.isfinite(native.get("peak_day", np.nan)):
            audit.at[oid, "status"] = "no_fitted_epoch"
            continue
        audit.at[oid, "status"] = "included"
        offset = audit.at[oid, "bts_mjd"] - d[0, 0]
        packed = mc.pack(history, empty, ebv, f=profile)
        def vector(phase):
            # Only the fitted phase and its descendants in features_a.vec can change.
            fit = profile[1].copy()
            fit[2] = phase
            anchor, diag = mc.corrected(fit, mc.pairs(history, ebv))
            obs = np.r_[packed["gr"], fit[:11], fit[13:28]]
            return np.r_[obs, packed["measured"], anchor, diag].astype("f4")
        original_vector = np.r_[packed["observer"], packed["measured"], packed["anchored"], packed["diagnostic"]].astype("f4")
        np.testing.assert_array_equal(vector(profile[1, 2]), original_vector)
        for key, change in [("pipeline", None), *EPOCHS.items()]:
            target = None if change is None else offset + change
            hp = profile[1, 2] if target is None else target
            result = native if target is None else gp.curve(oid, d, ebv, zz, K, target)
            np.testing.assert_allclose(result["peak_sd"], native["peak_sd"], atol=1e-10)
            if target is not None:
                assert abs(result["peak_day"] - target) < 1e-9
            color = result.get("rest_C", np.nan)
            if target is None:
                np.testing.assert_allclose(color, a.at[oid, "rest_C"], equal_nan=True, atol=1e-9)
            features.append(vector(hp))
            colors.append(color)
            records.append(dict(oid=oid, condition=key, truth=m.at[oid, "truth"], H_epoch=hp,
                                B_median=result["peak_day"], rest_C=color,
                                shifted_outside_window=target is not None and not 0 <= target <= 90))
        if i % 150 == 0:
            print("Recomputed features", i + 1, "of", len(candidates), flush=True)
    events = pd.DataFrame(records)
    assert not audit.status.eq("candidate").any()
    assert len(events) == 6 * audit.status.eq("included").sum()
    X = np.stack(features)
    assert X.shape == (len(events), 121)
    idx = pd.Index(events.oid + "/" + events.condition)
    af = a.loc[events.oid].copy()
    af.index = idx
    af["rest_C"] = colors
    hf = pd.DataFrame(index=idx)
    for k in range(5):
        pred, _ = F.frozen(X, k)
        hf[k] = pred(X)[:, 2]
    scored = infer.frozen(af, hf)[0]
    native = events.condition.eq("pipeline")
    ids = events.loc[native, "oid"]
    np.testing.assert_allclose(hf[native.values].values, h.loc[ids].values, atol=1.e-8, rtol=0)
    for arm, label in ARMS.items():
        events[label] = scored[arm].to_numpy()
        cut = cuts[arm]["binding"]
        events[label + "_call"] = events[label] > cut
        np.testing.assert_allclose(events.loc[native, label], pipeline.loc[ids, arm], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(events.loc[native, label + "_call"], pipeline.loc[ids, arm] > cut)
    results, influence = summarize(events, cuts)
    check_archive(ARCHIVE)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for name, frame in [("historical", pd.DataFrame(historical)), ("screen", audit.reset_index()),
                        ("events", events), ("conditions", results), ("leave_one_Ibc_out", influence)]:
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.17g", lineterminator="\n")
    print(pd.crosstab(audit.status, audit.truth))
    print(results[["arm", "condition", "positive", "negative", "TP", "FP", "AP", "changed_vs_pipeline", "changed_vs_published"]].to_string(index=False))
    print(influence.groupby("arm").agg({"delta_AP": ["min", "max"], "delta_recall": ["min", "max"]}))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="oanet074-") as temp:
        run(Path(temp))
