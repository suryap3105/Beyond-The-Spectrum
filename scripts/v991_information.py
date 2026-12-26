"""Matched observation-channel refits on historical parents."""
import gzip
import json

import joblib
import numpy as np
import pandas as pd

from v97_ztf_data import raw_file
from v98_curves import detections
from v98_features import draws, view
from v98_heads import calibrate, apply_calibration
from v99_frontier import choose, decisions
from v99_heads import learner
from v99_protocol import CACHE
from v99_study import prediction_frame
from v99_temporal_split import schedule
from v991_common import CL, OLD, bind_inputs, check_roles, measures, write


def i_measurements(oid, row, detection):
    path = raw_file(oid)
    if path is None or not len(detection):
        return None
    blob = path.read_bytes()
    objects = json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)
    # Apply identical alert-quality and angular cuts to i. Remap its filter
    # only while calling the two-band flux conversion.
    candidates = [dict(x, fid=2) for x in objects if x.get("fid") == 3]
    a = detections(candidates, row.ra, row.dec)
    a = a[(a[:, 0] >= detection[:, 0].min()) & (a[:, 0] <= detection[:, 0].max())]
    a = a[a[:, 2] / a[:, 3] > 3]
    if len(a) < 5 or np.ptp(a[:, 0]) < 5:
        return None
    red = detection[(detection[:, 1] == 1) & (detection[:, 2] > 0)]
    if not len(red):
        return None
    dif = np.abs(a[:, :1] - red[:, 0])
    idx = dif.argmin(1)
    near = dif.min(1) <= 2
    colour = np.median(-2.5*np.log10(red[idx[near], 2]/a[near, 2])) if near.any() else np.nan
    return [np.log10(a[:, 2].max()), np.ptp(a[:, 0]), colour]


def run():
    bind_inputs()
    h = pd.read_csv(OLD / "lineage/parents.csv").set_index("object_id")
    blocks = schedule(h)
    check_roles(h, blocks)
    bank = joblib.load(CACHE / "physics.joblib")
    if list(bank["ids"]) != list(h.index):
        raise ValueError("Physical bank ID mismatch")
    visits = joblib.load(CACHE / "visits.joblib")
    eligible = h["sample"].eq("development") & h.truth.isin(CL) & h.redshift.gt(0) & h.Q_D
    unknown = bank["N"][:, 0]
    full = bank["A"][:, 0]
    thin = np.full_like(unknown, np.nan)
    optical = np.full((len(h), 3), np.nan)
    for j in np.flatnonzero(eligible):
        oid = h.index[j]
        d, _ = visits[oid]
        thin[j] = draws(view(d, d, "sparse"), np.nan, h.MWEBV.iloc[j], n=1)[0]
        other = i_measurements(oid, h.iloc[j], d)
        if other is not None:
            optical[j] = other
    host = pd.read_csv("results/phase_v98/acquisition/host_associations.csv.gz").set_index("oid").reindex(h.index)
    colours = host[["g_r","r_i"]].to_numpy()
    good_host = host.accepted.eq(True) & np.isfinite(colours).all(axis=1)
    dense = (h.n_g >= 10) & (h.n_r >= 10) & (h.pre_span >= 10) & (h.post_span >= 20)
    pairs = [
        ("cadence", eligible, thin, unknown),
        ("dense_cadence", eligible & dense, thin, unknown),
        ("signed_union", eligible & h.forced.gt(0), full, bank["C"][:, 0]),
        ("redshift", eligible, unknown, np.column_stack([full, h.redshift])),
        ("host_colours", eligible & good_host, full, np.column_stack([full, colours])),
        ("additional_i", eligible & np.isfinite(optical[:, 0]), full, np.column_stack([full, optical]))]
    forecasts, support, scores = [], [], []
    for comparison, mask, a, b in pairs:
        for block in blocks[4:8]:
            roles = {k: idx[mask.to_numpy()[idx]] for k in ("train","cal","threshold","test")
                     for idx in [block[k]]}
            usable = all(set(h.iloc[idx].truth) == set(CL) for idx in roles.values())
            for role, ix in roles.items():
                support.append(dict(comparison=comparison, fold=block["fold"], role=role,
                    parents=len(ix), Ibc=int(h.iloc[ix].truth.eq("Ibc").sum()), estimable=usable))
            if not usable:
                continue
            y = h.truth.map(dict(zip(CL, range(3)))).fillna(-1).to_numpy(int)
            tr, ca, th, te = [roles[k] for k in ("train","cal","threshold","test")]
            for side, x in (("control", a), ("added", b)):
                model = learner().fit(x[tr], y[tr])
                temp = calibrate(model.predict_proba(x[ca]), y[ca])
                pt = apply_calibration(model.predict_proba(x[th]), temp)
                threshold = choose(y[th] == 2, pt[:, 2])
                p = apply_calibration(model.predict_proba(x[te]), temp)
                decision = decisions(p, np.ones(len(te), bool), threshold)
                out = prediction_frame(h, te, p, decision, np.repeat("physical", len(te)))
                forecasts.append(out.assign(comparison=comparison, side=side, fold=block["fold"]))
    # With no forced visits in the earlier training roles, a separately
    # trained signed-visit head is unidentified. Test the measurement change
    # alone on the already qualified parents using the identical detection fit.
    for block in blocks[4:8]:
        te = block["test"]
        te = te[h.forced.iloc[te].gt(0).to_numpy()]
        if set(h.iloc[te].truth) != set(CL):
            continue
        tr, ca, th = [block[k] for k in ("train","cal","threshold")]
        y = h.truth.map(dict(zip(CL,range(3)))).fillna(-1).to_numpy(int)
        model = learner().fit(full[tr], y[tr])
        temp = calibrate(model.predict_proba(full[ca]), y[ca])
        threshold = choose(y[th]==2,apply_calibration(model.predict_proba(full[th]),temp)[:,2])
        for side, x in (("control",full),("added",bank["C"][:,0])):
            p = apply_calibration(model.predict_proba(x[te]),temp)
            d = decisions(p,np.ones(len(te),bool),threshold)
            out = prediction_frame(h,te,p,d,np.repeat("physical",len(te)))
            forecasts.append(out.assign(comparison="signed_inference_sensitivity",side=side,fold=block["fold"]))
    write(pd.DataFrame(support), "information/support.csv")
    all_rows = pd.concat(forecasts, ignore_index=True)
    write(all_rows, "information/forecasts.csv.gz")
    from v991_stats import differences
    intervals = []
    for comp, sub in all_rows.groupby("comparison"):
        u = sub[sub.side.eq("added")]
        v = sub[sub.side.eq("control")]
        intervals.append(dict(comparison=comp, **differences(u, v)))
        for side, t in sub.groupby("side"):
            scores.append(dict(comparison=comp, side=side, **measures(t)))
    write(pd.DataFrame(scores), "information/metrics.csv")
    write(pd.DataFrame(intervals), "information/paired.csv")


if __name__ == "__main__":
    run()
