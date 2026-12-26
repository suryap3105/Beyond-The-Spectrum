"""Inference on unlabelled calibrated detection tables and the archived replay set."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
from cohort import summarize, usable, posterior_features
from study import ROOT,I,F,O,sha,deploy,frame
from models import CL
from v98_features import draws
import v98_posterior as sp
from v99_fusion import posterior_record

def prepare_priors():
    txt=(ROOT.parent/"EXPERIMENTATION_HISTORY.md").read_text(encoding="utf-8")
    marker="yaml\nname: ZTF\n"
    tick=chr(96)*4
    body="name: ZTF\n"+txt.split(tick+marker,1)[1].split("\n"+tick,1)[0]
    data=body.replace("\n","\r\n").encode()
    assert hashlib.sha256(data).hexdigest()=="5ad2d0c09bc6e11ca295cdcc900a1056b15b9872e06f002d1281faaa39be99ff"
    path=ROOT/"ztf.yaml"
    if not path.exists():
        path.write_bytes(data)
    if path.read_bytes()!=data:
        raise ValueError("Changed priors")

def clip(a):
    """Adapted Superphot+ tail cut, retaining signed flux. See inputs/Superphot_LICENSE.txt."""
    rows=[]
    ok=True
    for b in (0,1):
        v=a[a[:,1]==b]
        if len(v)==0:
            ok=False
            continue
        t,f=v[:,0],abs(v[:,2])
        peak=int(np.argmax(f))
        cut=0
        with np.errstate(divide="ignore",invalid="ignore"):
            if peak+1<len(t):
                limit=.2*abs((f[-1]-f[peak])/(t[-1]-t[peak]))
                for j in range(2,len(t)-peak):
                    if abs((f[-j]-f[-1])/(t[-j]-t[-1]))<limit:
                        cut=j
        if cut:
            v=v[:-cut]
        f,e=abs(v[:,2]),v[:,3]
        ok &= bool(sum(f/e>3)>=5 and np.std(f)>=e.mean() and np.ptp(f)>=3*e.mean())
        rows.extend(v)
    out=np.asarray(rows,float).reshape(-1,4)
    return out[np.argsort(out[:,0],kind="stable")],ok

def extract(args):
    oid,d,z,ebv,host=args
    if not np.isfinite(d).all() or np.any(d[:,3]<=0) or not np.isfinite(ebv) or ebv<0:
        raise ValueError("Invalid detection or extinction: "+oid)
    if np.any(~np.isin(d[:,1],[0.,1.])):
        raise ValueError("Expected g/r only")
    d,qd=clip(np.unique(d,axis=0))
    v=usable(d)
    sp.PRIORS=ROOT/"ztf.yaml"
    s=None
    if qd and z>0 and np.isfinite(z):
        s=sp.fit_curve(oid,d,ebv)
    posterior=posterior_record(s)[0]
    post=posterior_features(posterior[None])[0][0]
    fz=np.r_[draws(d,z,ebv,n=1)[0],z].astype("f4") if z>0 and np.isfinite(z) else np.full(61,np.nan,"f4")
    return dict(gr=summarize(d,ebv),post=post,z=fz,host=host),v,qd,len(d)

def raw(h,d,workers=1):
    if not h.index.is_unique or not h.parent.is_unique or not set(d.object_id)<=set(h.index):
        raise ValueError("Check object and parent IDs")
    if set(h.columns)-{"parent","ra","dec","redshift","MWEBV","g_r","r_i","accepted","peak_mjd","aliases"}:
        raise ValueError("Unexpected metadata, use unlabelled columns only")
    if set(d.columns)!={"object_id","mjd","band","flux","error"}:
        raise ValueError("Unexpected detection fields")
    prepare_priors()
    digest=json.loads((O/"forecast_hashes.json").read_text())["results/v10.joblib"]
    if sha(O/"v10.joblib")!=digest:
        raise ValueError("Changed model")
    best,blind=joblib.load(O/"v10.joblib")
    jobs=[]
    for oid,r in h.iterrows():
        part=d[d.object_id==oid].copy()
        part["band"]=part.band.map({"g":0,"r":1})
        det=part[["mjd","band","flux","error"]].to_numpy(float)
        host=np.array([r.get("g_r",np.nan),r.get("r_i",np.nan)],dtype="f4")
        if r.get("accepted",False)!=True or not np.isfinite(host).all():
            host[:]=np.nan
        jobs.append((oid,det,float(r.get("redshift",np.nan)),float(r.MWEBV),host))
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res=list(pool.map(extract,jobs))
    else:
        res=list(map(extract,jobs))
    x={k:np.stack([r[0][k] for r in res]) for k in res[0][0]}
    p,e,r=deploy(best,blind,x,np.arange(len(h)),np.array([v[1] for v in res]))
    return frame(h,np.arange(len(h)),p,e,r).assign(Q_D=[v[2] for v in res],n=[v[3] for v in res])

def replay(workers):
    h=pd.read_csv(I/"replay_hosts.csv",index_col="object_id",float_precision="round_trip")
    host=pd.read_csv(I/"host_associations.csv.gz",index_col="oid")[["accepted","g_r","r_i"]]
    d=pd.read_csv(I/"replay_detections.csv.gz",float_precision="round_trip")
    out=raw(h.join(host),d,workers)
    ref=pd.read_csv(O/"forecast.csv",index_col="object_id",float_precision="round_trip").loc[h.index]
    u=pd.read_csv(F/"cohort.csv",index_col="object_id").loc[h.index]
    chk=out[["parent","n","Q_D","route","decision"]].copy()
    chk["n_ref"]=u.n
    chk["qualified_ref"]=u.Q_D
    chk["max_error"]=(ref[CL]-out[CL]).abs().max(axis=1)
    chk["decision_match"]=ref.decision==out.decision
    chk["pass"]=chk.decision_match & (out.route==ref.route) & (out.n==u.n) & (out.Q_D==u.Q_D) & np.isclose(
        ref[CL],out[CL],atol=2e-6,rtol=0,equal_nan=True).all(1)
    chk.to_csv(O/"raw_replay.csv")
    print("Raw forecast replay",len(chk),"max abs error",chk.max_error.max(),"passed",sum(chk["pass"]),flush=True)
    if not chk["pass"].all():
        print(chk[~chk["pass"]].head().to_string())
        raise ValueError("Raw forecast replay failed")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--objects",type=Path)
    parser.add_argument("--detections",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.replay:
        replay(args.workers)
    else:
        if not (args.objects and args.detections and args.out):
            parser.error("Pass --objects --detections --out or --replay")
        meta=pd.read_csv(args.objects,index_col="object_id",float_precision="round_trip")
        obs=pd.read_csv(args.detections,float_precision="round_trip")
        raw(meta,obs,args.workers).to_csv(args.out,mode="x")
