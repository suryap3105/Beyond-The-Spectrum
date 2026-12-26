"""Repair the band-specific interpolation checks without modifying prior experiments."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "v10_n6/results"
HORIZONS = (10, 15, 25)
FEATURES = [f"{b}_dm{day}" for b in "gr" for day in HORIZONS]


def declines(history):
    """Return archived values, corrected values and actual interpolation gaps."""
    t, band, flux, err = np.asarray(history, dtype=float).T
    assert np.isfinite(history).all() and np.all(err > 0) and np.all(np.diff(t) >= 0)
    t = t - t[0]
    old, corrected, gaps = {}, {}, {}
    for b, name in enumerate("gr"):
        valid = np.flatnonzero((band == b) & (flux >= 3 * err))
        if len(valid) < 2:
            continue
        times = t[valid]
        mags = 27.5 - 2.5 * np.log10(flux[valid])
        peak = mags.argmin()
        for days in HORIZONS:
            when = times[peak] + days
            right = times.searchsorted(when)
            if right == len(times) or times[right] - when > 4:
                continue
            key = f"{name}_dm{days}"
            dm = np.interp(when, times, mags) - mags[peak]
            gaps[key] = times[right] - times[right - 1]
            # N6 allowed any preceding observation, even one in a different band.
            if times[right] - t[valid[right] - 1] <= 8:
                old[key] = dm
            if gaps[key] <= 8:
                corrected[key] = dm
    return old, corrected, gaps


def repaired_inputs():
    import core6 as c
    from history5 import raw
    from tail6 import common

    _, full, *_ = joblib.load(c.N / "observed.joblib")
    historical, _ = raw()
    visits = pd.read_csv(c.T / "visits.csv.gz")
    later = {o: g[["mjd", "band", "flux", "sigma"]].to_numpy() for o,g in visits.groupby("oid")}
    assert set(full).isdisjoint(historical) and set(full).isdisjoint(later) and set(later).isdisjoint(historical)
    curves = {**full, **historical, **later}
    selected = c.table(ARCHIVE / "static_inputs.csv.gz")
    saved = pd.read_csv(c.T / "trajectories.csv.gz").query("arm=='full'").set_index("oid")
    saved = pd.concat([saved, c.table(c.T / "historical_features.csv.gz")]).loc[selected.index]
    assert saved.index.is_unique
    np.testing.assert_allclose(saved[common], selected[common], atol=1e-12)
    roles = c.table(ARCHIVE / "partitions.csv").role.reindex(saved.index).fillna("dense")
    roles.loc[roles.eq("external")] = np.where(roles.index[roles.eq("external")].isin(historical),
                                               "historical", "later")
    changes, old, new = [], [], []
    for oid in saved.index:
        curve = curves[oid]
        assert len(curve) == saved.at[oid,"n"]
        before, after, gap = declines(curve)
        old.append(before)
        new.append(after)
        assert after.keys() <= before.keys()
        for key in sorted(before.keys() - after.keys()):
            changes.append(dict(oid=oid, role=roles[oid], feature=key, old=before[key], gap_days=gap[key]))
    original = pd.DataFrame(old,index=saved.index,columns=FEATURES)
    corrected = pd.DataFrame(new,index=saved.index,columns=FEATURES)
    np.testing.assert_allclose(saved[FEATURES], original, rtol=1e-6, atol=1e-6)
    repaired = saved.copy()
    # Reuse the archived floating-point values everywhere the measurement is valid.
    repaired[FEATURES] = saved[FEATURES].where(corrected.notna())
    c.save(changes,"removed_declines.csv")
    summary = []
    for role, group in saved.groupby(roles):
        for key in FEATURES:
            n = group[key].notna().sum()
            kept = repaired.loc[group.index,key].notna().sum()
            summary.append(dict(role=role,feature=key,available=n,retained=kept,removed=n-kept))
    c.save(summary,"coverage.csv")
    print("Checked",len(saved),"histories. Removed",len(changes),"unsupported declines",flush=True)
    print(pd.DataFrame(summary).pivot(index="role",columns="feature",values="removed"),flush=True)
    return saved, repaired


def des_selection():
    import core6 as c
    registry = pd.read_csv(ARCHIVE/"des_registry.csv",low_memory=False).set_index("oid",verify_integrity=True)
    visits = pd.read_csv(ARCHIVE/"des_visits.csv.gz",usecols=["oid","mjd","band"])
    gr = visits[visits.band.isin(["g","r"])].copy()
    gr["night"] = np.floor(gr.mjd)
    counts = gr.groupby("oid").night.nunique()
    assert set(counts.index) == set(registry.index[registry.eligible])
    # Counts are available only for the originally eligible rows. Narrowing the
    # cut cannot admit an originally ineligible row.
    roster = registry[["pool","eligible","matched","g","r","i","nights"]].copy()
    roster["gr_nights"] = counts
    roster["eligible_gr"] = roster.eligible & roster.gr_nights.ge(4)
    roster["matched_gri"] = roster.eligible_gr & roster.i.ge(2)
    scored = pd.read_csv(ARCHIVE/"matched_des_scores.csv",usecols=["oid"]).oid.unique()
    assert set(scored) == set(registry.index[registry.truth.notna()])
    assert roster.loc[scored,"eligible_gr"].all()
    assert (roster.loc[scored,"matched"] == roster.loc[scored,"matched_gri"]).all()
    c.save(roster.reset_index(),"des_eligibility.csv.gz")
    c.save(roster.groupby("pool")[["eligible","eligible_gr","matched","matched_gri"]].sum().reset_index(),
           "des_counts.csv")
