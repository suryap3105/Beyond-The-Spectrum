"""Native light curves and parent identity screening. Temporal class labels are never loaded."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from v96_census import aliases
from v97_ztf_bank import quality
from v98_protocol import CACHE, OLD, ROOT, csv, jsonfile, sha

FIELDS = ["mjd","band","flux","error"]
EMPTY = np.empty((0,4),dtype=float)


def array(p):
    if p.empty:return EMPTY.copy()
    return p.assign(band=p.band.map({"g":0,"r":1}))[FIELDS].sort_values("mjd").to_numpy(dtype=float)


def frame(a):
    q=pd.DataFrame(a,columns=FIELDS)
    q["band"]=q.band.map({0:"g",1:"r"})
    return q


def detections(rows,ra,dec):
    p=pd.DataFrame(rows)
    if not len(p):return EMPTY.copy()
    sign=p.isdiffpos.astype(str).str.lower().map({"t":1,"true":1,"1":1,"f":-1,"false":-1,"0":-1,"-1":-1})
    amp=10**(.4*(27.5-p.magpsf))
    sep=np.hypot(((p.ra-ra+180)%360-180)*np.cos(np.deg2rad(dec)),p.dec-dec)*3600
    keep=p.fid.isin([1,2]) & p.rb.ge(.55) & p.magpsf.between(0,40,inclusive="neither") & p.sigmapsf.gt(0) & sep.le(3)
    a=np.column_stack((p.mjd,p.fid-1,amp*sign,amp*p.sigmapsf*np.log(10)*.4))[keep]
    a=np.unique(a[np.isfinite(a).all(1)],axis=0)
    return a


def qualify(a):
    if not len(a):return EMPTY.copy(),False
    q,passed,_=quality(frame(a))
    return array(q),bool(passed)


def data():
    CACHE.mkdir(exist_ok=True)
    hist=pd.read_csv(OLD/"manifest.csv").query("sample!='temporal'").copy()
    hist["subtype"]=hist.supervision_subtype
    curves={}
    requested=set(hist.object_id)
    for f in sorted(OLD.glob("photometry_*.csv.gz")):
        for (oid,stream),p in pd.read_csv(f).groupby(["object_id","stream"]):
            if oid in requested:curves.setdefault(oid,{})[stream]=array(p)
    for name in ("future","expansion"):
        h=pd.read_csv(ROOT/"lineage"/(name+".csv")).query("reason.isna()",engine="python").copy()
        h["sample"]=name
        if "type" in h:h["subtype"]=h["type"]
        h["fold"]=-1
        for i,row in h.iterrows():
            path=CACHE/"alerts"/(row.object_id+".json.gz")
            raw=detections(json.loads(gzip.decompress(path.read_bytes())),row.ra,row.dec)
            full,eligible=qualify(raw)
            curves[row.object_id]={"full":full,"early":raw[raw[:,0]<=raw[0,0]+14] if len(raw) else EMPTY.copy()}
            h.loc[i,"eligible"]=eligible
            h.loc[i,"n"]=len(full)
        hist=pd.concat([hist,h],ignore_index=True)
    for oid in hist.object_id:curves.setdefault(oid,{})
    if hist.parent.duplicated().any():raise ValueError("Repeated parent")
    hist["eligible"]=hist.eligible.fillna(False).astype(bool)
    csv(hist[["object_id","parent","sample","truth","five","subtype","fold","published_fold_z","redshift","MWEBV","ra","dec","eligible","n"]],"lineage/parents.csv")
    for view in ("full","early"):
        for pair in curves.values():pair.setdefault(view,EMPTY.copy())
    joblib.dump(curves,CACHE/"curves.joblib",compress=2)


def ssl_population():
    from v98_acquire import vet
    old=pd.read_csv("results/phase_v96/identity_records.csv.gz",usecols=["ra","dec","aliases"])
    hist=pd.read_csv(OLD/"roster.csv")
    new=pd.concat([pd.read_csv(ROOT/"lineage"/(k+".csv")) for k in ("future","expansion")])
    hist=pd.concat([hist,new],ignore_index=True)
    hist["aliases"]=hist[["object_id","parent","IAUID"]].fillna("").agg("|".join,axis=1)
    old=pd.concat([old,hist[old.columns]])
    rows=[];curves={}
    for oid in pd.read_csv(OLD/"published_photometric_roster.csv",usecols=["NAME"]).NAME:
        p=CACHE/"alerts"/(oid+".json.gz")
        records=json.loads(gzip.decompress(p.read_bytes()))
        if not records:
            rows.append((oid,np.nan,np.nan));continue
        obs=pd.DataFrame(records).dropna(subset=["ra","dec"])
        if not len(obs):rows.append((oid,np.nan,np.nan));continue
        ra,dec=obs.ra.median(),obs.dec.median()
        rows.append((oid,ra,dec))
        curves[oid]=detections(records,ra,dec)
    h=pd.DataFrame(rows,columns=["object_id","ra","dec"]).assign(IAUID="",parent=lambda q:q.object_id.str.lower())
    finite=h.ra.notna()&h.dec.notna()
    accepted=vet(h[finite],old)
    blind=accepted[accepted.reason.eq("")].object_id
    csv(pd.concat([accepted,h[~finite].assign(reason="no broker coordinates")]).sort_values("object_id"),"lineage/unlabelled_audit.csv.gz")
    joblib.dump({i:curves[i] for i in blind if len(curves.get(i,[]))>=4},CACHE/"ssl_curves.joblib",compress=2)


if __name__=="__main__":
    import sys
    for stage in sys.argv[1:]:{"data":data,"ssl":ssl_population}[stage]()
