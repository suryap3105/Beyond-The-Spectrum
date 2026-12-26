"""Signed visit errors separated into independent and shared reference components."""
import gzip
import json
import joblib
import numpy as np
import pandas as pd
from v98_curves import detections,qualify,EMPTY
from v98_forced import calibrate,combine
from v99_protocol import CACHE,CACHE98,ROOT,V98,csv

def observed(det):
    return np.column_stack((det,np.full(len(det),-1),np.zeros(len(det))))

def reference_visits(table,det):
    if table.empty:return np.empty((0,6))
    g=table.drop_duplicates(["fid","pid"]).copy()
    anchor=det[np.argmax(det[:,2]-det[:,3]),0] if len(det) else g.loc[(g.flux/g.error).idxmax(),"mjd"]
    g=g[g.mjd.between(anchor-120,anchor+180)].copy()
    if g.empty:return np.empty((0,6))
    _,logs=calibrate(g,det)
    groups=pd.DataFrame(logs).rename(columns={"fid":"fid","rfid":"rfid"})
    groups["group"]=np.arange(len(groups))
    g=g.merge(groups[["fid","rfid","group","offset","offset_error"]],on=["fid","rfid"],validate="many_to_one")
    neighbor=np.where(g.distnr.ge(0)&g.distnr.le(g.sciinpseeing)&g.magnr.between(5,35),10**(.4*(27.5-g.magnr)),0)
    ind=np.hypot(g.error,neighbor*.4*np.log(10)*g.magzpscirms.fillna(0))
    out=np.column_stack((g.mjd,g.fid-1,g.flux-g.offset,ind,g.group,g.offset_error))
    return out[np.argsort(out[:,0],kind="stable")]

def merged(det,force):
    if not len(force):return observed(det)
    keep=np.ones(len(det),bool)
    for b in (0,1):
        t=np.sort(force[force[:,1]==b,0]);ix=np.flatnonzero(det[:,1]==b)
        if len(t):
            j=t.searchsorted(det[ix,0])
            keep[ix]=np.minimum(abs(t[(j-1).clip(0)]-det[ix,0]),abs(t[j.clip(max=len(t)-1)]-det[ix,0]))>2/86400
    a=np.vstack([observed(det[keep]),force]);return a[np.argsort(a[:,0],kind="stable")]

def perturb(a,rng,count,correlated=True):
    ind=a[:,3];shared=a[:,5]
    noise=rng.normal(size=(count,len(a)))*ind
    if correlated and np.any(shared):
        _,idx=np.unique(a[:,4],return_inverse=True)
        noise+=rng.normal(size=(count,idx.max()+1))[:,idx]*shared
    elif np.any(shared):noise+=rng.normal(size=noise.shape)*shared
    return a[:,2]+noise

def tap_visits(t,meta):
    if t.empty:return t
    h=meta.reindex(t.oid)
    sep=3600*np.hypot(((t.ra.to_numpy()-h.ra.to_numpy()+180)%360-180)*np.cos(np.deg2rad(h.dec.to_numpy())),t.dec.to_numpy()-h.dec.to_numpy())
    keep=(sep<=3)&pd.to_numeric(t.procstatus,errors="coerce").eq(0)&t.programid.eq(1)&t.dubious.eq(False)&t.isdiffpos.isin([-1,1])&t.mag.between(0,40)&t.e_mag.gt(0)&t.magzpsci.between(20,32)
    t=t[keep].copy();amp=10**(.4*(27.5-t.mag));t["flux"]=t.isdiffpos*amp
    t["error"]=.4*np.log(10)*np.hypot(amp*t.e_mag,t.flux*np.hypot(t.magzpsciunc.fillna(0),t.magzpscirms.fillna(0)))
    return t

def build(roster_path):
    h=pd.read_csv(V98/"lineage/parents.csv").copy()
    old=joblib.load(CACHE98/"curves.joblib")
    b=pd.read_csv(ROOT/"acquisition/historical.csv")
    fresh=pd.read_csv(roster_path);fresh=fresh[fresh.reason.fillna("").eq("")].assign(sample="prospective",truth=np.nan,subtype=np.nan)
    new=pd.concat([b,fresh],ignore_index=True)
    for row in new.itertuples():
        p=CACHE/"alerts"/(row.object_id+".json.gz")
        if not p.exists():p=CACHE98/"alerts"/p.name
        raw=detections(json.loads(gzip.decompress(p.read_bytes())),row.ra,row.dec)
        raw=raw[(raw[:,0]>=row.epoch-120)&(raw[:,0]<=row.epoch+180)]
        d,good=qualify(raw);old[row.object_id]={"full":d}
        new.loc[new.object_id==row.object_id,"eligible"]=good
    h=pd.concat([h,new],ignore_index=True).set_index("object_id")
    if not h.index.is_unique or not h.parent.is_unique:raise ValueError("Repeated physical identity")
    original=pd.read_csv(V98/"acquisition/accepted_visits.csv.gz")
    extra=pd.concat([pd.read_csv(p) for p in pd.read_csv(ROOT/"acquisition/tap_batches.csv").file],ignore_index=True)
    extra=tap_visits(extra,h)
    visits=pd.concat([original,extra],ignore_index=True).drop_duplicates(["oid","fid","pid"])
    visits=visits[visits.oid.isin(h.index)]
    by={i:g for i,g in visits.groupby("oid")}
    records=[];data={}
    for i,r in h.iterrows():
        d=old[i]["full"];f=reference_visits(by[i],d) if i in by else np.empty((0,6))
        u=merged(d,f);marg=u[:,:4].copy();marg[:,3]=np.hypot(u[:,3],u[:,5])
        qd=bool(r.eligible);qu=qd or (len(f)>0 and qualify(marg)[1])
        # Every contributing visit must already exist at the historical cutoff.
        end=u[:,0].max() if len(u) else (r.epoch+180 if np.isfinite(r.epoch) else np.nan)
        records.append(dict(object_id=i,available_mjd=end,Q_D=qd,Q_U=qu,forced=len(f),n=len(d),
            n_g=(d[:,1]==0).sum(),n_r=(d[:,1]==1).sum(),peak_mag=27.5-2.5*np.log10(d[:,2].max()) if len(d) and d[:,2].max()>0 else np.nan,
            peak_snr=np.max(d[:,2]/d[:,3]) if len(d) else np.nan,
            pre_span=(d[np.argmax(d[:,2]),0]-d[:,0].min()) if len(d) else np.nan,
            post_span=(d[:,0].max()-d[np.argmax(d[:,2]),0]) if len(d) else np.nan))
        data[i]=(d,f)
    stats=pd.DataFrame(records).set_index("object_id")
    h=h[["parent","sample","truth","subtype","redshift","MWEBV","ra","dec"]].join(stats)
    cachepath=CACHE/"visits.joblib";tmp=cachepath.with_suffix(".partial");joblib.dump(data,tmp,compress=2);tmp.replace(cachepath)
    csv(h.reset_index(),"lineage/parents.csv")
    oldcov=pd.read_csv(V98/"acquisition/coverage.csv.gz").set_index("object_id")
    misses=oldcov.query("sample=='supplement' and truth=='Ibc' and not C_qualified").index
    csv(h.loc[misses].reset_index(),"acquisition/forced_recovery.csv")
    print(h.groupby("sample")[["Q_D","Q_U","forced"]].sum(),flush=True)
if __name__=="__main__":
    import sys
    build(sys.argv[1])
