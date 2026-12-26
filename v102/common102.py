"""Shared inputs, measurements and cohort definition. No evaluation truths here."""
import sys, json, gzip
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v101"))
import base as B
from probes import folds, matrix
D=json.loads((HERE/"design.json").read_text())
R=HERE/"results"
MODEL=R/"models"
BLOCKS=D["blocks"]
HOST=["g_r","r_i","r","err_g","err_r","err_i","radius","offset_radii","separation"]
def digests(paths):
    return {p.relative_to(HERE.parent).as_posix():B.sha(p) for p in sorted(paths) if p.is_file()}
def verify(file):
    record=json.loads(file.read_text())["sha256"]
    for name,val in record.items():
        if B.sha(HERE.parent/name)!=val:raise ValueError("Unsealed edit "+name)
    return len(record)
def lock(file,paths):
    file.write_text(json.dumps({"sha256":digests(paths)},indent=2),encoding="utf-8")
def split(h,y,te):
    old=h.prior_support.to_numpy()
    f=folds(y,np.flatnonzero(h.archival),old,np.select([h.original,h.new_dated],[0,1],default=2))
    idx=np.flatnonzero(h.dated)
    ref=np.flatnonzero(h.original)
    assert np.all(y[te]==-1) and not np.intersect1d(idx,te).size
    assert (h.iloc[idx].label_available_mjd<=B.DATE).all() and h.iloc[idx].parent.is_unique
    assert h.iloc[idx].ok_gr.all() and not h.iloc[idx][["protected","overlaps_later","ambiguous"]].any().any()
    w=np.ones(len(y))
    for c in range(3):
        for keep in [True,False]:
            q=(y==c)&(old==keep)
            w[q]=sum(q[ref])/sum(q[idx])
            assert np.isclose(w[idx][q[idx]].sum(),sum(q[ref]))
    return idx,ref,f,w
def context(ids):
    h=pd.read_csv(B.V/"inputs/host_associations.csv.gz",index_col="oid",float_precision="round_trip").reindex(ids)
    good=h.accepted.eq(True)&np.isfinite(h[["g_r","r_i"]]).all(axis=1)
    return h[HOST].where(good,axis=0)
def curves(h):
    v=joblib.load(B.V/"inputs"/"visits.joblib")
    meta=pd.read_csv(B.S/"intake.csv",index_col=0,float_precision="round_trip")
    for oid in h.index[h["sample"].eq("broker")]:
        b=meta.loc[oid]
        raw=json.loads(gzip.decompress((B.S/"alerts"/(oid+".json.gz")).read_bytes()))
        d=B.detections(raw,b.ra,b.dec)
        d,_=B.clip(d[(d[:,0]>=b.peak-120)&(d[:,0]<=b.peak+180)])
        v[oid]=(d,np.empty((0,6)))
    for oid,r in h.iterrows():
        d,f=v[oid]
        assert len(d)==r.n and len(f)==r.forced and B.usable(d)==r.ok_gr
        if r.dated:
            assert d[:,0].max()<=B.DATE
    return v
def data():
    h,x,y,te=B.dataset()
    with np.load(R/"physical.npz",allow_pickle=False) as a:
        assert np.array_equal(h.index,a["ids"])
        x.update({k:a[k] for k in BLOCKS})
    return h,x,y,te
def arms(x):
    sel=json.loads((R/"features.json").read_text())
    for group in ("scatter","values"):
        x[group]=np.column_stack([x[k][:,j] for k in BLOCKS for j,n in enumerate(sel[k]) if n.endswith("_sigma")==(group=="scatter")])
    x["mask"]=np.isfinite(matrix(x,"+".join(BLOCKS))).astype("f4")
    comb={"base":[],"full":BLOCKS,**{"add_"+k:[k] for k in BLOCKS},
       **{"drop_"+k:[b for b in BLOCKS if b!=k] for k in BLOCKS},
       "availability":["mask"],"values":["values"],"scatter":["scatter"]}
    return {k:"+".join(["gr","z"]+v) for k,v in comb.items()}
