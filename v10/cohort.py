"""Build one row per parent, with separate observation and label cutoffs."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json
import re
import hashlib

import numpy as np
import pandas as pd
import joblib
from scipy.spatial import cKDTree

from benchmark import ROOT, INPUT, load, sha, CL
from v96_census import aliases
from v98_features import compute, seed
from v99_photometry import merged
from v8_fetch import family

FEATURES = ROOT / "features"
CUTOFF = 60675.0
RELEASE = 60383.0  # 2024-03-14 UTC (Superphot+ spectroscopic release)
TARGETS = ["SN Ib", "SN Ic", "SN Ic-BL", "SN IIb"]
CONTROL = {"SN Ia-91T":"SN Ia-91T-like", "SN Ia-91bg":"SN Ia-91bg-like",
           "SN Iax":"SN Iax[02cx-like]"}


def sky(rows):
    ra, dec = np.deg2rad(rows.ra.astype(float)), np.deg2rad(rows.dec.astype(float))
    return np.column_stack([np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)])


def veto(rows, old):
    names = set().union(*(aliases(s) for s in old.aliases))
    by_name = np.array([bool(names & aliases(oid, parent)) for oid,parent in zip(rows.index,rows.parent)])
    tree = cKDTree(sky(old.dropna(subset=["ra","dec"])))
    distance = tree.query(sky(rows))[0]
    return by_name | (distance <= 2*np.sin(np.deg2rad(3/3600)/2))


def protected():
    ident = pd.read_csv(INPUT/"identity_records.csv.gz")
    used = ident.role.fillna("").str.contains("eval|reserve|control|template",case=False)
    old = ident[ident.parent.isin(ident.loc[used,"parent"])].copy()
    old["aliases"] = old.aliases.fillna("") + "|" + old.parent.astype(str) + "|" + old.object_id.astype(str)
    return old


def usable(a):
    return len(np.unique(np.floor(a[a[:,2]/a[:,3] >= 3,0]))) >= 2


def summarize(a, ebv):
    """Observer-frame shape, signed visit support and signal quality."""
    a = np.ascontiguousarray(a, dtype=float)
    base = compute(a, np.nan, float(ebv), np.nan, 1, seed(a))[0]
    extra = []
    for b in (0,1):
        part = a[a[:,1]==b]
        if not len(part):
            extra.extend([0.,np.nan,np.nan,np.nan])
            continue
        t, _, flux, err = part.T
        sn = flux / err
        extra.extend([np.log1p(len(np.unique(np.floor(t)))),np.max(sn),
                      np.mean(sn<0),np.log10(np.median(err))])
    return np.r_[base,extra].astype("f4")


def thin(a):
    nights = np.floor(a[:,0])
    return a[np.isin(nights,np.unique(nights)[::2])]


def gr_features(d,f,ebv):
    if len(f):
        force = f[:,:4].copy()
        force[:,3] = np.hypot(f[:,3],f[:,5])
        signed = merged(d,f)
        union = signed[:,:4].copy()
        union[:,3] = np.hypot(signed[:,3],signed[:,5])
    else:
        union,force = d,np.empty((0,4))
    views = dict(gr=d,thin=thin(d),force=force,union=union)
    return ({key:summarize(a,ebv) for key,a in views.items()},
            {key:usable(a) for key,a in views.items()})


def posterior_features(post):
    valid = np.isfinite(post).all(axis=(1,2))
    retained = np.delete(post,3,axis=2)
    return np.median(retained,axis=1).astype("f4"),valid


def verified_manifest():
    manifest = json.loads((ROOT/"inputs.json").read_text())
    for name, info in manifest.items():
        if sha(INPUT/name)!=info["sha256"]:
            raise ValueError(f"Input hash failed: {name}")


def prepare():
    verified_manifest()
    D = load()
    h = D.h.copy()
    visits = joblib.load(INPUT/"visits.joblib")
    spec = pd.read_csv(INPUT/"dataset_spec_pruned.csv").set_index("NAME")
    if spec.index.duplicated().any():
        raise ValueError("Duplicate spectroscopic identifier")
    match = spec.reindex(h.index)
    dist = np.linalg.norm(sky(h)-sky(match.rename(columns={"RA":"ra","DEC":"dec"})),axis=1)
    confirmed = h.subtype.replace(CONTROL).eq(match.CLASS) & (dist<2*np.sin(np.deg2rad(3/3600)/2))
    h["label_available_mjd"] = np.where(confirmed,RELEASE,np.nan)
    h["protected"] = veto(h,protected())
    later = h["sample"].eq("future")
    prior = h[later].copy()
    prior["aliases"] = prior.parent + "|" + prior.index
    h["overlaps_later"] = veto(h,prior)
    # Never train on a counterpart of an evaluation parent or an ambiguous peer.
    near = cKDTree(sky(h)).query(sky(h),k=2)[0][:,1]
    h["ambiguous"] = near<=2*np.sin(np.deg2rad(3/3600)/2)
    h["eligible"] = (h["sample"].isin(["development","acquired","supplement","expansion"])
                     & h.truth.isin(CL) & h.available_mjd.le(CUTOFF)
                     & h.label_available_mjd.le(CUTOFF) & ~h.protected & ~h.overlaps_later & ~h.ambiguous)
    host = pd.read_csv(INPUT/"host_associations.csv.gz").set_index("oid").reindex(h.index)
    colours = host[["g_r","r_i"]].to_numpy(float)
    good = host.accepted.eq(True) & np.isfinite(colours).all(axis=1)
    colours[~good] = np.nan
    h["has_host"] = good
    h["dense"] = h.n_g.ge(10) & h.n_r.ge(10) & h.pre_span.ge(10) & h.post_span.ge(20)
    posterior, h["posterior"] = posterior_features(D.post)
    arrays = {"post":posterior,"host":colours.astype("f4")}
    views,flags = [],[]
    for oid,row in h.iterrows():
        d,f = visits[oid]
        if len(d)!=row.n or len(f)!=row.forced:
            raise ValueError("Unaligned light curve: "+oid)
        if row.eligible and any(len(a) and max(a[:,0])>CUTOFF for a in (d,f)):
            raise ValueError("Historical visit beyond training cutoff")
        a,b = gr_features(d,f,row.MWEBV)
        views.append(a)
        flags.append(b)
    for name in views[0]:
        arrays[name] = np.stack([v[name] for v in views])
        h["ok_"+name] = [v[name] for v in flags]
    # z changes rest-frame times, luminosities, and the explicit redshift column together.
    z = h.redshift.to_numpy(float)
    z[z<=0] = np.nan
    arrays["z"] = np.column_stack([D.bank["A"][:,0],z]).astype("f4")
    arrays["z"][~np.isfinite(z)]=np.nan
    FEATURES.mkdir(exist_ok=True)
    h.to_csv(FEATURES/"cohort.csv")
    np.savez_compressed(FEATURES/"physical.npz",ids=h.index.to_numpy(str),**arrays)
    print(h.loc[h.eligible].groupby(["sample","truth"]).agg(
        enrolled=("parent","size"),usable=("ok_gr","sum"),forced=("ok_force","sum")))
    print(h.loc[h.eligible & h.ok_gr,"subtype"].value_counts().to_dict())
    print("Ready",len(h), flush=True)


def nuclear():
    """External, nuclear-selected sample. Never enters the historical forecast."""
    verified_manifest()
    h = pd.read_csv(FEATURES/"cohort.csv").set_index("object_id")
    h["aliases"] = h.index+"|"+h.parent
    meta = pd.read_csv(INPUT/"classified_sources.csv").rename(
        columns={"ZTF_ID":"object_id","RA":"ra","DEC":"dec","classification":"subtype"}).set_index("object_id")
    meta["truth"] = meta.subtype.replace({"SN Iax[02cx-like]":"SN Iax"}).map(lambda v:family(str(v)))
    tab = meta[meta.truth.isin(CL)].copy()
    tab["parent"] = [next(iter(aliases(v)),k) for k,v in zip(tab.index,tab.TNS_Name)]
    tab["protected"] = veto(tab,protected())
    tab["prior_match"] = veto(tab,h)
    tab["new_parent"] = ~tab.prior_match & ~tab.protected
    tab["same_subtype"] = tab.subtype.eq(h.subtype.reindex(tab.index).replace(CONTROL))
    tab["ambiguous"] = (tab.parent.duplicated(False) | tab.index.duplicated(False) |
        (cKDTree(sky(tab)).query(sky(tab),k=2)[0][:,1] <= 2*np.sin(np.deg2rad(3/3600)/2)))
    tab["conflict"] = tab.index.isin(h.index) & ~tab.same_subtype
    tab["included"] = ~tab.protected & ~tab.ambiguous & ~tab.conflict
    values, flags, stretches = [],[],[]
    with ZipFile(INPUT/"sne_sources.zip") as z:
        for oid in tab.index:
            if not re.fullmatch(r"ZTF[0-9]{2}[a-z]{7}",oid):
                raise ValueError("Invalid catalog identifier")
            data = pd.read_csv(BytesIO(z.read(f"sne_sources/{oid}.csv")),comment="#")
            bands = data["filter"].map({"g.ztf":0,"r.ztf":1,"i.ztf":2})
            a = np.column_stack([data.JD-2400000.5,bands,data.flux,data.flux_unc])
            a = np.unique(a[np.isfinite(a).all(axis=1)&(a[:,3]>0)],axis=0)
            gr = a[a[:,1]<2]
            if len(gr):
                peak = gr[np.argmax(gr[:,2]/gr[:,3]),0]
                a = a[(a[:,0]>=peak-120)&(a[:,0]<=peak+90)]
            gr = a[a[:,1]<2]
            i = a[a[:,1]==2].copy()
            i[:,1]=1
            bright = gr[gr[:,2]/gr[:,3]>=5]
            q = {"force":gr,"bright":bright,"thin":thin(gr),"i":i}
            values.append({k:summarize(v,0.) for k,v in q.items()})
            flags.append({k:usable(v) for k,v in q.items()})
            stretches.append(len(gr))
    out={}
    for k in values[0]:
        out[k] = np.stack([r[k] for r in values])
        tab["ok_"+k] = [v[k] for v in flags]
    tab["visits"] = stretches
    tab.to_csv(FEATURES/"nuclear.csv")
    np.savez_compressed(FEATURES/"nuclear.npz",ids=tab.index.to_numpy(str),**out)
    print(tab.loc[tab.subtype.isin(TARGETS)].groupby("subtype")[
        ["included","new_parent","same_subtype","ok_force","ok_i"]].sum())
    print("Independent channel study",tab.loc[tab.included].truth.value_counts().to_dict())


if __name__ == "__main__":
    prepare()
    nuclear()
