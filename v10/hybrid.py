"""Research-only extension of the historical F0 checkpoint, supporting unlabelled CSV input."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
from benchmark import Data,infer
from predict import clip,prepare_priors,sp,posterior_record,draws,usable,summarize,frame
from study import ROOT,O,I,F,CL
from models import decisions

KEY="six_nights_gr@0.50"

def extract(job):
    oid,d,ebv,z=job
    if not np.isfinite(d).all() or np.any(d[:,3]<=0) or not np.isfinite(ebv) or ebv<0:
        raise ValueError("Invalid measurements for "+oid)
    d,qd=clip(np.unique(d,axis=0))
    sp.PRIORS=ROOT/"ztf.yaml"
    p=sp.fit_curve(oid,d,ebv) if qd and np.isfinite(z) and z>0 else None
    post,meta=posterior_record(p)
    return qd,usable(d),summarize(d,ebv),draws(d,z,ebv),post,meta

def raw(h,d,workers):
    if set(h.columns)-{"parent","redshift","MWEBV","ra","dec"} or not h.index.is_unique or not h.parent.is_unique:
        raise ValueError("Need unlabelled unique parents")
    if set(d.columns)!={"mjd","band","flux","error","object_id"} or not set(d.object_id)<=set(h.index):
        raise ValueError("Unexpected detection fields")
    prepare_priors()
    h=h.copy()
    if "redshift" not in h:
        h["redshift"]=np.nan
    h.loc[~np.isfinite(h.redshift)|h.redshift.le(0),"redshift"]=np.nan
    a=d.copy()
    a["band"]=a.band.map({"g":0,"r":1})
    jobs=[(oid,a.loc[a.object_id.eq(oid),["mjd","band","flux","error"]].to_numpy(float),
           r.MWEBV,r.redshift) for oid,r in h.iterrows()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        qd,valid,gr,phys,post,meta=map(np.array,zip(*pool.map(extract,jobs)))
    h["Q_D"]=qd
    h["Q_U"]=qd
    h["forced"]=0
    D=Data(h,{"A":phys},post,meta)
    cp=joblib.load(ROOT/"benchmark"/"F0.joblib")
    p,d,r=infer(cp["model"],D,np.arange(len(h)),cp["cal"],cp["threshold"])
    j=(d<0)&valid
    p[d<0]=np.nan
    if j.any():
        m,_=joblib.load(O/"sparse_research.joblib")[KEY]
        p[j]=m.predict({"gr":gr},np.flatnonzero(j))
        d[j]=decisions(p[j],m.cut)
        r[j]="sparse"
    return frame(h,np.arange(len(h)),p,d,r)

def verify(w):
    h=pd.read_csv(I/"replay_hosts.csv",index_col="object_id",float_precision="round_trip")
    d=pd.read_csv(I/"replay_detections.csv.gz",float_precision="round_trip")
    forecast=raw(h,d,w)
    t=pd.read_csv(O/"sparse_scores.csv.gz",index_col="object_id",float_precision="round_trip")
    ref=t[t.arm.eq("F0+"+KEY)].loc[h.index]
    assert np.array_equal(ref.decision,forecast.decision)
    diff=np.nanmax(np.abs(forecast[CL].values-ref[CL].values))
    print("F0 + sparse raw replay",len(h),"error",diff,forecast.route.value_counts().to_dict())
    assert np.allclose(ref[CL],forecast[CL],equal_nan=True,atol=2e-6,rtol=0)
    forecast["error"]=(forecast[CL]-ref[CL]).abs().max(axis=1)
    forecast.to_csv(O/"hybrid_replay.csv")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    for name in ["objects","detections","out"]:
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.replay:
        verify(args.workers)
    else:
        if not (args.objects and args.detections and args.out):
            parser.error("Pass --objects --detections --out or --replay")
        h=pd.read_csv(args.objects,index_col="object_id",float_precision="round_trip")
        d=pd.read_csv(args.detections,float_precision="round_trip")
        raw(h,d,args.workers).to_csv(args.out,mode="x")
