"""Native-band measurements for specialist experiments. Fluxes use AB zero point 27.5."""
from itertools import combinations

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from scipy.special import log_ndtr, softmax

from v96_census import OUT, PS1, ZIP

INVALID, UNKNOWN, PRESENT, ABSENT = "invalid", "unresolved", "present", "absent"
BANDS = {"PS1":"griz", "ZTF":"gri", "ATLAS":"co"}
RED = {"PS1":"r", "ZTF":"r", "ATLAS":"o"}
PHASES = (0, 15, 35)
K = 2.5 / np.log(10)
HALF = np.sqrt(2*np.log(2))


def nightly(frame):
    """Collapse repeat measurements before making claims about temporal coverage."""
    out = {}
    for band, obs in frame.groupby("band"):
        t, f, e = obs[["mjd","flux","error"]].to_numpy(float).T
        ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0)
        t, f, e = t[ok], f[ok], e[ok]
        if not len(t):
            continue
        _, idx = np.unique(np.floor(t), return_inverse=True)
        w = 1/e**2
        sums = np.bincount(idx, weights=w)
        out[band] = (np.bincount(idx, weights=w*t)/sums, np.bincount(idx, weights=w*f)/sums,
                     1/np.sqrt(sums))
    return out


def pulse(t, f, e):
    """Time in rest days. Marginalize a nonnegative amplitude on an asymmetric Gaussian grid."""
    if len(t) < 5 or max(f/e) < 5:
        return None
    peak = t[np.argmax(f)]
    grid = np.meshgrid(peak + np.arange(-12, 13, 3), [3.,7.,14.,24.,40.],
                       [5.,12.,24.,45.,75.], indexing="ij")
    center, rise, fall = (x.ravel() for x in grid)
    dt = t[None,:] - center[:,None]
    model = np.exp(-.5*(dt/np.where(dt<0,rise[:,None],fall[:,None]))**2)
    # Working fractional model scatter; signed fluxes enter every likelihood.
    err = np.hypot(e, .06*np.max(f))
    numerator = model @ (f/err**2)
    precision = (model**2) @ (1/err**2)
    sigma = 1/np.sqrt(precision)
    amp = numerator / precision
    chi2 = np.sum(((f-amp[:,None]*model)/err)**2, axis=1)
    weight = softmax(-.5*chi2 + np.log(sigma) + log_ndtr(amp/sigma))
    if not np.isfinite(weight).all() or np.min(chi2)/max(1,len(t)-4) > 4:
        return {"invalid":True}
    def moment(values, extra=0):
        mean = weight @ values
        return mean, np.sqrt(weight @ ((values-mean)**2+extra))
    # A peak must be bracketed by actual flux changes on independent nights.
    mid, et = moment(center)
    a, ea = moment(amp, sigma**2)
    before = (t < mid-1) & (t >= mid-35)
    after = (t > mid+1) & (t <= mid+60)
    near = np.abs(t-mid) <= 6
    if (a <= 0 or ea/a > .35 or et > 5 or not np.any(near & (f/e >= 4))
            or any(not np.any(side & (a-f > 2*np.hypot(e,ea))) for side in (before,after))):
        return None
    pre, post = moment(HALF*rise), moment(HALF*fall)
    def crossing(side):
        # Detections on opposite sides of half-maximum in the correct temporal order.
        idx = np.flatnonzero(side)
        lo = idx[f[idx] + e[idx] < .5*a]
        hi = idx[f[idx] - e[idx] > .5*a]
        return bool(len(lo) and len(hi) and
                    (min(lo)<max(hi) if np.all(t[idx]<mid) else min(hi)<max(lo)))
    return dict(t=mid, et=et, a=a, ea=ea, rise=pre if crossing(before) else None,
                fall=post if crossing(after) else None,
                width=moment(HALF*(rise+fall)) if crossing(before) and crossing(after) else None)


def extract(frame, system, z, zerr, extinction=None, window=1.0):
    """Return measurements plus a support verdict for every requested property, even on empty input."""
    bands = BANDS[system]
    curves = nightly(frame[frame.band.isin(list(bands))].drop_duplicates(["band","mjd","flux","error"]))
    z_ok = np.isfinite(z) and z > 0
    zerr_ok = z_ok and np.isfinite(zerr) and zerr >= 0
    ref = min((t.min() for t,_,_ in curves.values()), default=0)
    peaks, rows = {}, []
    def add(group, feature, value=None, state=UNKNOWN):
        if value is None:
            rows.append((group,feature,state,np.nan,np.nan))
        else:
            v, e = value
            if not np.isfinite(v+e) or e < 0:
                rows.append((group,feature,INVALID,np.nan,np.nan))
            else:
                rows.append((group,feature,ABSENT if state == ABSENT else PRESENT,v,e))

    mu = Planck18.distmod(z).value if z_ok else np.nan
    dmu = (Planck18.distmod(z+zerr).value-Planck18.distmod(max(z-zerr,z*.05)).value)/2 if zerr_ok else np.nan
    for b in bands:
        peak = None
        if z_ok and b in curves:
            t,f,e = curves[b]
            peak = pulse((t-ref)/(1+z),f,e)
        invalid = peak is not None and peak.get("invalid")
        failure = INVALID if invalid or not z_ok else UNKNOWN
        peaks[b] = None if invalid else peak
        peak = peaks[b]
        amplitude = None
        if peak and zerr_ok and extinction is not None and np.isfinite(extinction.get(b,np.nan)):
            amplitude = (27.5-2.5*np.log10(peak["a"])-mu-extinction[b],
                         np.hypot(K*peak["ea"]/peak["a"], dmu))
        add("brightness", b+"_distance_scaled_mag", amplitude, failure)
        for key in ("rise","fall","width"):
            pair = peak[key] if peak and zerr_ok else None
            if pair:
                v,e = pair
                pair = (v,np.hypot(e,v*zerr/(1+z)))
            add("temporal", b+"_"+key+"_half", pair, failure)

    anchor = peaks[RED[system]]
    direct = {}
    for phase in PHASES:
        for b in bands:
            chosen = None
            if anchor and b in curves and zerr_ok:
                t,f,e = curves[b]
                dt = (t-ref)/(1+z) - anchor["t"] - phase
                loc = np.argmin(abs(dt))
                clock = np.hypot(anchor["et"], abs(phase)*zerr/(1+z))
                if abs(dt[loc])+clock <= 7 and f[loc] >= 4*e[loc]:
                    chosen = (t[loc], f[loc], e[loc])
            direct[b,phase] = chosen
        for a,b in combinations(bands,2):
            x,y = direct[a,phase],direct[b,phase]
            colour = None
            if x and y and abs(x[0]-y[0])/(1+z) <= window:
                # Direct, distinct-band data; assumes independent reported flux errors.
                colour = (-2.5*np.log10(x[1]/y[1]), K*np.hypot(x[2]/x[1],y[2]/y[1]))
            add("colour",f"{a}-{b}_{phase}",colour)
    for b in bands:
        p0,p1,p2 = [direct[b,t] for t in PHASES]
        decline = None
        if p0 and p1 and p1[0]>p0[0]:
            decline = (2.5*np.log10(p0[1]/p1[1]), K*np.hypot(p0[2]/p0[1],p1[2]/p1[1]))
        add("decline",b+"_decline_15",decline)
        # A tested increase between these two windows is a limited photometric property.
        # It does not identify a secondary maximum or determine spectral subtype.
        flag, state = None, UNKNOWN
        if p1 and p2 and p2[0]>p1[0]:
            diff = (p2[1]-p1[1])/np.hypot(p1[2],p2[2])
            if abs(diff)>=3:
                state = PRESENT if diff>0 else ABSENT
                flag = (float(diff>0),0.)
        add("morphology",b+"_brightens_15_35",flag,state)
    return pd.DataFrame(rows,columns=["group","feature","state","value","sigma"])


def extract_hosts(hosts, visits, system, view="full"):
    groups = dict(tuple(visits.groupby("object_id")))
    result = []
    for oid,h in hosts.iterrows():
        p = groups.get(oid, visits.iloc[:0])
        if view == "red_only":
            p = p[p.band==RED[system]]
        elif view == "alternate_nights":
            nights = np.sort(np.floor(p.mjd.unique()).astype(int))
            p = p[np.floor(p.mjd).isin(np.unique(nights)[::2])]
        elif view != "full":
            raise ValueError(view)
        if system=="ATLAS":
            ext = {"c":h.A_c,"o":h.A_o}
        else:
            # Foreground coefficients used by the historical PS1 adapter.
            coefs = {"g":3.61,"r":2.59,"i":1.91,"z":1.50} if system=="PS1" else {}
            ext = {b: h.MWEBV*k for b,k in coefs.items()}
        rows = extract(p,system,h.redshift,h.zerr,ext)
        result.append(rows.assign(object_id=oid,system=system,view=view))
    return pd.concat(result,ignore_index=True)


if __name__ == "__main__":
    h = pd.read_csv(PS1/"PS1_hosts.csv",index_col="object_id")
    p = pd.read_csv(PS1/"PS1_visits.csv.gz")
    tables = [extract_hosts(h,p,"PS1",view) for view in ("full","red_only","alternate_nights")]
    pd.concat(tables).to_csv(OUT/"ps1_evidence.csv.gz",index=False,compression=ZIP)
