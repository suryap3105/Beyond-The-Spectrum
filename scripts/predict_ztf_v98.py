"""Classify unseen parents from native ZTF signed g/r difference flux (zeropoint 27.5)."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from v98_protocol import ROOT
from v98_curves import FIELDS,EMPTY,array,qualify
from v98_features import draws,view as make_view
from v98_forced import calibrate,combine
from v98_fit import ARMS,apply_calibration,decision,sp_features


def prepare_forced(table,det):
    """Accept calibrated visit records or archived raw native difference-PSF columns."""
    if table.empty:return EMPTY.copy()
    table=table.copy()
    if "forcediffimflux" in table:
        required=["forcediffimfluxunc","magzpsci","magzpsciunc","magzpscirms","procstatus","rfid","fid","pid","distnr","magnr","sciinpseeing"]
        missing=set(required)-set(table)
        if missing:raise ValueError("Missing native forced columns "+str(sorted(missing)))
        if "mjd" not in table:table["mjd"]=table.jd-2400000.5
        status=pd.to_numeric(table.procstatus,errors="coerce")
        table=table[status.eq(0)&table.fid.isin([1,2])&table.magzpsci.between(20,32)&table.forcediffimfluxunc.gt(0)].drop_duplicates("pid")
        scale=10**(.4*(27.5-table.magzpsci))
        table["flux"]=scale*table.forcediffimflux
        table["error"]=np.hypot(scale*table.forcediffimfluxunc,
                              table.flux*np.hypot(table.magzpsciunc.fillna(0),table.magzpscirms.fillna(0))*np.log(10)*.4)
    if table.empty:return EMPTY.copy()
    if not table.fid.isin([1,2]).all() or not np.isfinite(table[["mjd","flux","error"]]).all().all() or not table.error.gt(0).all():
        raise ValueError("Invalid forced visit")
    return calibrate(table,det)[0]


def raw_design(checkpoint,oid,h,visits,forced,regime,view,encoder=None):
    rep=ARMS[checkpoint["name"]][0]
    det,eligible=qualify(visits)
    early=visits[visits[:,0]<=visits[0,0]+14] if len(visits) else EMPTY
    original=make_view(det,early,view)
    combined=combine(det,forced)
    z=np.nan if regime=="unknown_z" else h.get("redshift",np.nan)
    blocks=[]
    if rep[0] in "ABC":
        a=original if view not in ("full","unknown_z") or rep[0]=="A" else forced if rep[0]=="B" else combined
        blocks.append(draws(a,z,h.MWEBV))
        if "X" in rep:
            from v98_shape import add_shape
            blocks[0]=add_shape(blocks[0])
    if "S" in rep:
        from v98_posterior import fit_curve
        n=12 if blocks else 129
        sp=np.full((n,15 if regime=="full" else 12),np.nan,dtype=np.float32)
        if eligible and view in ("full","unknown_z"):
            fitted=fit_curve(oid,det,h.MWEBV)
            if fitted is not None and fitted["median_chisq"]<=1.2:
                s=fitted["draws"]
                samples=np.vstack([np.median(s,axis=0),s[np.arange(n-1)%len(s)]])
                sp[:]=sp_features(samples,fitted["max_flux"],z if regime=="full" else None)
        blocks.append(sp)
    if "E" in rep:
        from v98_encoder import encode,tokens
        emb=encode(encoder,[tokens(original)])[0] if len(original) else np.full(64,np.nan)
        blocks.append(np.repeat(emb[None,:],12 if blocks else 1,axis=0))
    if "H" in rep:raise ValueError("The separate SDSS experiment requires its association catalogue")
    if "L" in rep:
        from v98_legacy import values
        from v98_fit import legacy
        vals=values(oid,h,original,view)
        cols=checkpoint.get("legacy_columns")
        if cols is None:cols=legacy(view).columns
        x=np.array([vals.get(c,np.nan) for c in cols],dtype=np.float32)
        blocks.append(np.repeat(x[None,:],12 if blocks else 1,axis=0))
    a=np.concatenate(blocks,axis=1) if len(blocks)>1 else blocks[0]
    return a,eligible,eligible or (len(forced)>0 and qualify(combined)[1])


def classify(visits,hosts,forced=None,regime="full",view=None,checkpoint=None,encoder_path=None):
    view=view or regime
    if regime not in ("full","unknown_z") or view not in ("full","unknown_z","early","sparse","g_only","r_only"):
        raise ValueError("Unknown inference regime or view")
    if view=="unknown_z" and regime!="unknown_z":raise ValueError("Use the redshift-independent checkpoint for unknown_z")
    if hosts.index.hasnans or not hosts.index.is_unique:raise ValueError("Each parent needs one distinct ID")
    if "MWEBV" not in hosts or not np.isfinite(hosts.MWEBV).all():raise ValueError("Missing foreground extinction")
    if not set(["object_id",*FIELDS])<=set(visits) or not visits.object_id.isin(hosts.index).all():raise ValueError("Invalid detection schema or parent")
    if not visits.band.isin(["g","r"]).all() or not np.isfinite(visits[["mjd","flux","error"]]).all().all() or not visits.error.gt(0).all():raise ValueError("Invalid native detections")
    if forced is not None and not forced.object_id.isin(hosts.index).all():raise ValueError("Unknown forced parent")
    if checkpoint is None:
        config=json.loads((ROOT/"protocol/deployment.json").read_text())[regime]
        checkpoint=joblib.load(config["checkpoint"])
        encoder_path=config.get("encoder")
    if checkpoint["regime"]!=regime:raise ValueError("Checkpoint regime mismatch")
    encoder=None
    if "E" in ARMS[checkpoint["name"]][0]:
        import torch
        from v98_encoder import Encoder
        encoder=Encoder();encoder.load_state_dict(torch.load(encoder_path,map_location="cpu",weights_only=True)["state"]);encoder.eval()
    ix=[];flags=[];features=[]
    for oid,h in hosts.iterrows():
        p=array(visits.loc[visits.object_id.eq(oid)].drop_duplicates(FIELDS))
        f=prepare_forced(forced.loc[forced.object_id.eq(oid)],qualify(p)[0]) if forced is not None else EMPTY
        a,old,new=raw_design(checkpoint,oid,h,p,f,regime,view,encoder)
        ix.append(oid);flags.append((old,new));features.append(a)
    classes=checkpoint["classes"]
    if not ix:return pd.DataFrame(index=hosts.index,columns=[*classes,"eligible","union_eligible","support","decision"])
    raw,support=checkpoint["head"].predict(np.stack(features))
    prob=apply_calibration(raw,checkpoint["temperature"]);prob[~support]=checkpoint["head"].prior
    result=pd.DataFrame(prob,index=pd.Index(ix,name="object_id"),columns=classes)
    from v98_heads import evidence_score
    result["Ibc_evidence_score"]=evidence_score(prob,checkpoint.get("calibration_prior",checkpoint["head"].prior),classes.index("Ibc"))
    known=hosts.redshift.gt(0).fillna(False).values if regime=="full" and "redshift" in hosts else np.full(len(ix),regime!="full")
    result["eligible"]=np.array(flags)[:,0]&known;result["union_eligible"]=np.array(flags)[:,1]&known
    result["support"]=support
    result["decision"]=decision(prob,checkpoint["threshold"],classes,support)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("hosts");p.add_argument("visits");p.add_argument("output")
    p.add_argument("--forced");p.add_argument("--no-redshift",action="store_true");p.add_argument("--view")
    args=p.parse_args()
    classify(pd.read_csv(args.visits),pd.read_csv(args.hosts,index_col="object_id"),pd.read_csv(args.forced) if args.forced else None,
             "unknown_z" if args.no_redshift else "full",args.view).to_csv(args.output)
