"""Supplementary support diagnostic. LOSS observations never enter ZTF models."""
import sys
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from screen import D, pd, np, save
from resolve import OID


def measurements():
    d = pd.read_csv(D/"photometry/native_measurements.csv", float_precision="round_trip")
    review = pd.read_csv(D/"resolution/resolved_identity.csv")
    row = review.loc[review.oid.eq(OID)].squeeze()
    assert row.status == "screen_clear" and not row.training_approved and not row.host_verified
    assert d.parent.eq(OID).all() and not d.use_as_ztf.any() and d.partition.eq("quarantine").all()
    d = d.loc[d.system.eq("kait4")].copy()
    # Arbitrary independent scales per passband. No colour or filter conversion.
    d["relative_flux"] = 10**(-.4*(d.mag - 15))
    d["sigma"] = (.4*np.log(10))*d.mag_error*d.relative_flux
    d = d.loc[d.relative_flux >= 3*d.sigma].copy()
    d["day"] = d.mjd-d.mjd.min()
    return d.loc[d.day <= 90].copy()


def sample(v):
    support = pd.read_csv(D/"paired/support.csv")
    donor, = support.donor.dropna().unique()
    z = pd.read_csv(D/"bank/ztf_visits.csv")
    z = z.loc[z.oid.eq(donor)].sort_values("mjd")
    nights = z.drop_duplicates(subset="mjd").groupby(np.floor(z.mjd)).day.min().to_numpy()
    epochs = v.drop_duplicates("epoch").set_index("epoch")
    delta = abs(epochs.day.to_numpy()[:,None]-nights[None,:])
    i,j = linear_sum_assignment(np.where(delta <= 1.5, delta, 1e6))
    valid = delta[i,j] <= 1.5
    matched = pd.DataFrame(dict(epoch=epochs.index[i[valid]], donor=donor, donor_day=nights[j[valid]],
                                lag=delta[i[valid],j[valid]]))
    return v.merge(matched, on="epoch", validate="many_to_one"), len(nights)


def summarize(view, d, donor_nights):
    r = d.loc[d.band.eq("R")].sort_values("mjd")
    colour = d.pivot(index="epoch", columns="band", values="view_mag").reindex(columns=["V","R"]).dropna()
    return dict(view=view, parent=OID, partition="quarantine", system="kait4", measurements=len(d),
                epochs=d.epoch.nunique(), span=d.day.max()-d.day.min(), R_count=len(r),
                R_span=r.day.max()-r.day.min(), R_endpoint_change=r.view_mag.iloc[-1]-r.view_mag.iloc[0] if len(r)>1 else np.nan,
                VR_pairs=len(colour), median_V_minus_R=(colour.V-colour.R).median() if len(colour) else np.nan,
                donor_nights=donor_nights if view=="matched" else np.nan, score_available=False,
                rise_verified=False, training_approved=False)


def run(out):
    v = measurements()
    matched, nights = sample(v)
    noisy = v.copy()
    noisy["relative_flux"] += np.random.default_rng(20141029).normal(size=len(v))*np.sqrt(3)*v.sigma
    noisy["sigma"] *= 2
    third = v.day.max()/3
    views = {"original":v, "matched":matched, "no_early":v[v.day>=third], "no_late":v[v.day<=2*third],
             "noisy":noisy[noisy.relative_flux>=3*noisy.sigma], "R_only":v[v.band=="R"]}
    members, summary = [], []
    for name, visits in views.items():
        d = visits.assign(view=name, view_mag=15-2.5*np.log10(visits.relative_flux))
        assert not d.duplicated(["epoch","band"]).any() and d.relative_flux.ge(3*d.sigma).all()
        members.append(d)
        summary.append(summarize(name, d, nights))
    out.mkdir()
    save(out/"membership.csv",pd.concat(members, ignore_index=True))
    save(out/"summary.csv",summary)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
