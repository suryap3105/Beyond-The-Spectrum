"""Predict native ZTF g/r parents from signed 27.5-zero-point difference flux and host metadata."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from v98_curves import qualify, array
from v98_posterior import fit_curve
from v99_heads import Data
from v99_fusion import posterior_record,raw_physics
from v99_photometry import reference_visits,merged
from v99_protocol import ROOT,CL,sha
from v99_study import infer,prediction_frame

def classify(observations,hosts,forced=None,checkpoint=ROOT/"deployment/model.joblib"):
    import json
    checkpoint=Path(checkpoint)
    identity=checkpoint.with_name("identity.json")
    if identity.exists() and sha(checkpoint)!=json.loads(identity.read_text())["model_sha256"]:
        raise ValueError("Checkpoint differs from the trained model identity")
    cp=joblib.load(checkpoint);model=cp["model"]
    h=hosts.copy().set_index("object_id") if "object_id" in hosts else hosts.copy()
    if not h.index.is_unique:raise ValueError("Duplicate host ID")
    h.index.name="object_id"
    if h.empty:return pd.DataFrame(columns=["object_id","parent","Q_D","Q_U","redshift",*CL,"decision","route","S_m"])
    if "parent" not in h:h["parent"]=h.index
    if h.parent.isna().any() or h.parent.duplicated().any():raise ValueError("Duplicate or missing physical parent")
    h["truth"]="";h["subtype"]=""
    if "redshift" not in h:h["redshift"]=np.nan
    if "MWEBV" not in h or not np.isfinite(h.MWEBV).all():raise ValueError("A finite MWEBV is required for each host")
    t=observations
    if not set(t.object_id).issubset(h.index):raise ValueError("Detection ID missing from hosts")
    if not t.band.isin(["g","r"]).all() or not np.isfinite(t[["mjd","flux","error"]]).all().all() or not t.error.gt(0).all():
        raise ValueError("Expected signed, finite g/r flux and strictly positive errors")
    by=dict(tuple(t.groupby("object_id"))) if len(t) else {}
    if forced is None:forced=pd.DataFrame()
    if len(forced) and not set(forced.oid).issubset(h.index):raise ValueError("Forced visit ID missing from hosts")
    fb=dict(tuple(forced.groupby("oid"))) if len(forced) else {}
    rows=[];posts=[];metadata=[]
    for i,r in h.iterrows():
        a=np.unique(array(by.get(i,t.iloc[:0])),axis=0)
        d,qd=qualify(a);tab=fb.get(i,forced.iloc[:0])
        f=reference_visits(tab,d);u=merged(d,f);marg=u[:,:4].copy()
        marg[:,3]=np.hypot(u[:,3],u[:,5])
        qu=qd or (bool(len(f)) and qualify(marg)[1])
        h.loc[i,["Q_D","Q_U","forced"]]=[qd,qu,len(f)]
        rows.append(raw_physics(i,r,d,f,cp["legacy_columns"]))
        res=fit_curve(i,d,r.MWEBV) if qd and model.recipe.base.startswith("F") else None
        p,m=posterior_record(res);posts.append(p);metadata.append(m)
    bank={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    D=Data(h,bank,np.asarray(posts),np.asarray(metadata));ix=np.arange(len(h))
    p,d,r=infer(model,D,ix,cp["cal"],cp["threshold"])
    return prediction_frame(h,ix,p,d,r).drop(columns=["truth","subtype"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["hosts","detections","output"]:p.add_argument("--"+name,required=True)
    p.add_argument("--forced",help="Accepted calibrated public forced visits, in the V9.8 acquisition schema")
    args=p.parse_args()
    read=lambda f:pd.read_csv(f,float_precision="round_trip")
    classify(read(args.detections),read(args.hosts),read(args.forced) if args.forced else None).to_csv(args.output,index=False)
