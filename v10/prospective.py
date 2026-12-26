"""Offline shadow intake and opening guards. No scheduled collection, submission or promotion."""
from datetime import date,timedelta
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from cohort import aliases,sky,veto,protected
from study import O,ROOT,F,I,sha,CL,codes
from models import assess
from predict import raw

GATES={"recall":(.60,1),"precision_083":(.70,1),"AP":(.65,1),"macro_F1":(.80,1),
       "loss":(.60,-1),"balanced":(.65,-1),"FPR":(.04,-1),"low":(.60,1)}
START=date(2026,12,1)
END=date(2027,11,30)
OPEN=date(2028,3,3)
MINIMUM=100
EPOCH=date(1858,11,17)

def evaluate(metrics):
    return {k:bool(np.isfinite(metrics[k]) and s*(metrics[k]-v)>=0) for k,(v,s) in GATES.items()}

def allow_open(today):
    if today<OPEN:
        raise ValueError("Unopened until "+OPEN.isoformat())

def dates(h,d,asof):
    peak=h.peak_mjd
    if not (peak.ge((START-EPOCH).days)&peak.lt((END-EPOCH).days+1)).all():
        raise ValueError("Peak outside enrollment window")
    if not (peak+90<=(asof-EPOCH).days-2).all():
        raise ValueError("Require 90 days follow-up and two-day lag")
    if not set(d.object_id)<=set(h.index):
        raise ValueError("Unknown parent")
    p=peak.reindex(d.object_id).to_numpy()
    if not d.mjd.between(p-120,p+90).all():
        raise ValueError("Out-of-window visits")

def check_parents(h,history):
    if h.empty or h.parent.isna().any() or not h.parent.is_unique or not h.index.is_unique:
        raise ValueError("Invalid parent list")
    if not (h.ra.between(0,360,inclusive="left") & h.dec.between(-90,90)).all():
        raise ValueError("Invalid coordinates")
    if (cKDTree(sky(h)).query(sky(h),k=2)[0][:,1]<=2*np.sin(np.deg2rad(3/3600)/2)).any():
        raise ValueError("Ambiguous peer")
    names=set()
    for oid,r in h.iterrows():
        a=aliases(oid,r.parent,r.aliases)
        if not a or names&a:
            raise ValueError("Duplicate aliases")
        names.update(a)
    for prev in history:
        if not len(prev):
            continue
        prev=prev.copy()
        prev["aliases"]=prev.index.astype(str)+"|"+prev.parent.astype(str)+"|"+prev.get("aliases",pd.Series("",index=prev.index)).fillna("")
        if veto(h.assign(parent=h.parent+"|"+h.aliases.fillna("")),prev).any():
            raise ValueError("Previous or protected identity")

def append(objects,photometry):
    today=date.today()
    ledger=ROOT/"shadow"
    h=pd.read_csv(objects,index_col="object_id")
    d=pd.read_csv(photometry)
    if set(h.columns)!={"parent","ra","dec","peak_mjd","MWEBV","aliases"}:
        raise ValueError("Only unlabelled, redshift-blind intake is allowed")
    dates(h,d,today)
    known=[pd.read_csv(F/"cohort.csv",index_col="object_id"),protected(),
           pd.read_csv(F/"nuclear.csv",index_col="object_id")]
    for f in ("IIb_screen.csv","yse_screen.csv"):
        known.append(pd.read_csv(O/f,index_col="object_id").dropna(subset=["ra","dec"]))
    known.extend(pd.read_csv(p,index_col="object_id") for p in ledger.glob("*/objects.csv"))
    check_parents(h,known)
    q=raw(h,d)
    batch=ledger/(today.isoformat()+"-"+sha(objects)[:16])
    batch.mkdir(parents=True,exist_ok=False)
    h.to_csv(batch/"objects.csv",mode="x")
    d.to_csv(batch/"visits.csv",index=False,mode="x")
    q.to_csv(batch/"forecasts.csv",mode="x")
    meta=dict(asof=today.isoformat(),model=sha(O/"v10.joblib"),files={p.name:sha(p) for p in batch.glob("*.csv")})
    with (batch/"lock.json").open("x") as f:
        json.dump(meta,f,indent=2)

def open_shadow(labels):
    allow_open(date.today())
    forecasts=[]
    for folder in (ROOT/"shadow").glob("*/"):
        lock=json.loads((folder/"lock.json").read_text())
        if date.fromisoformat(lock["asof"])>=OPEN or lock["model"]!=sha(O/"v10.joblib"):
            raise ValueError("Changed checkpoint or late prediction")
        for k,v in lock["files"].items():
            if sha(folder/k)!=v:
                raise ValueError("Broken shadow seal")
        forecasts.append(pd.read_csv(folder/"forecasts.csv",index_col="object_id"))
    if not forecasts:
        raise ValueError("No pre-label forecasts")
    q=pd.concat(forecasts,verify_integrity=True)
    g=pd.read_csv(labels,index_col="object_id").reindex(q.index)
    if not q.parent.is_unique or not g.parent.equals(q.parent):
        raise ValueError("Supply one row per enrolled physical parent including unknown truth")
    y=g.truth.map(codes).fillna(-1).to_numpy(int)
    j=y>=0
    d=q.decision.map(codes).fillna(-1).to_numpy(int)
    m=assess(y[j],q[CL].values[j],d[j])
    return dict(n_total=len(q),n_unlabelled_or_other=int(sum(~j)),metrics=m,gates=evaluate(m),
                sufficient=m["supported_Ibc"]>=MINIMUM,registered=False,
                promotion=False,scope="Exploratory shadow sample only")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--objects",type=Path)
    parser.add_argument("--detections",type=Path)
    parser.add_argument("--labels",type=Path)
    a=parser.parse_args()
    if a.labels:
        if a.objects or a.detections:
            parser.error("Cannot forecast and open labels in one operation")
        print(open_shadow(a.labels))
    elif a.objects and a.detections:
        append(a.objects,a.detections)
    else:
        print("Research only, no registration. Earliest opening",OPEN)
