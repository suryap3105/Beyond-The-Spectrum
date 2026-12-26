"""Keep signed difference flux, reference configurations and per-visit uncertainty."""
import gzip
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from v98_curves import EMPTY, qualify
from v98_protocol import CACHE, ROOT, csv


def same_position(ra,dec,h):
    return np.hypot(((ra-h.ra+180)%360-180)*np.cos(np.deg2rad(h.dec)),dec-h.dec)*3600


def packets(hosts):
    positions=hosts[["ra","dec"]].to_dict("index")
    for index,path in enumerate(sorted((CACHE/"packets").glob("*.json.gz"))):
        if index%2000==0:print("Reading native packet",index,flush=True)
        record=json.loads(gzip.decompress(path.read_bytes()))
        if not record["rows"]:continue
        oid=record["object_id"]
        center=positions[oid]
        sep=np.hypot(((record["ra"]-center["ra"]+180)%360-180)*np.cos(np.deg2rad(center["dec"])),record["dec"]-center["dec"])*3600
        for v in record["rows"]:
            if v.get("fid") not in (1,2):continue
            yield dict(oid=oid,packet_candid=str(record["candid"]),separation=sep,**{k:v.get(k) for k in ("pid","jd","fid","forcediffimflux","forcediffimfluxunc",
                 "magzpsci","magzpsciunc","magzpscirms","procstatus","rfid","distnr","magnr","sciinpseeing","diffmaglim","programid")})


def calibrate(g,det):
    if not len(g):return EMPTY.copy(),[]
    g=g.copy()
    # Anchor follow-up to the archived transient window. Later unrelated variability
    # at the same sky position must not be assigned to the historical explosion.
    if len(det):
        anchor=det[np.argmax(det[:,2]-det[:,3]),0]
    else:
        anchor=g.loc[(g.flux/g.error).idxmax(),"mjd"]
    g=g[g.mjd.between(anchor-120,anchor+180)].copy()
    logs=[]
    for (band,ref),v in g.groupby(["fid","rfid"],dropna=False):
        quiet=v[v.mjd<anchor-35]
        correction=baseline_err=0.
        if len(quiet)>=4 and np.floor(quiet.mjd).nunique()>=3:
            center=quiet.flux.median()
            mad=1.4826*np.median(np.abs(quiet.flux-center))
            clean=quiet[np.abs(quiet.flux-center)<=4*np.maximum(quiet.error,mad)]
            if len(clean)>=3:
                weights=1/clean.error**2
                correction=np.average(clean.flux,weights=weights)
                baseline_err=np.sqrt(max(1.,np.sum(weights*(clean.flux-correction)**2)/max(1,len(clean)-1))/weights.sum())
        # A reference neighbour inside the seeing disc raises the calibration
        # uncertainty by its flux times the measured zeropoint scatter.
        neighbour=np.where((v.distnr.ge(0))&(v.distnr<=v.sciinpseeing)&v.magnr.between(5,35),10**(.4*(27.5-v.magnr)),0.)
        ref_err=neighbour*np.log(10)*.4*v.magzpscirms.fillna(0.)
        g.loc[v.index,"flux"]=v.flux-correction
        g.loc[v.index,"error"]=np.sqrt(v.error**2+baseline_err**2+ref_err**2)
        logs.append(dict(fid=band,rfid=ref,n=len(v),baseline_visits=len(quiet),offset=correction,offset_error=baseline_err))
    return g.assign(band=g.fid-1)[["mjd","band","flux","error"]].sort_values("mjd").to_numpy(float),logs


def combine(d,f):
    if not len(f):return d.copy()
    if not len(d):return f.copy()
    keep=np.ones(len(d),dtype=bool)
    for b in (0,1):
        times=np.sort(f[f[:,1]==b,0])
        if not len(times):continue
        ix=np.flatnonzero(d[:,1]==b);t=d[ix,0]
        j=np.searchsorted(times,t)
        delta=np.minimum(abs(t-times[np.maximum(0,j-1)]),abs(t-times[np.minimum(j,len(times)-1)]))
        keep[ix]=delta>2/86400.
    allobs=np.vstack([d[keep],f])
    return allobs[np.argsort(allobs[:,0],kind="stable")]


def run():
    hosts=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    packet_visits=pd.DataFrame(packets(hosts))
    packet_visits["procstatus"]=pd.to_numeric(packet_visits.procstatus,errors="coerce")
    packet_visits["clean"]=packet_visits.procstatus.eq(0)&packet_visits.forcediffimfluxunc.gt(0)&np.isfinite(packet_visits.forcediffimflux)
    raw=packet_visits.sort_values(["clean","separation"],ascending=[False,True]).drop_duplicates(["oid","pid"]).copy()
    raw["mjd"]=raw.jd-2400000.5
    tap=pd.concat([pd.read_csv(p,dtype={"parent_candid":str}) for p in sorted((CACHE/"forced").glob("*.csv.gz")) if p.stat().st_size>600],ignore_index=True)
    tap=tap[tap.oid.isin(hosts.index)].copy()
    tap["separation"]=np.hypot(((tap.ra-tap.oid.map(hosts.ra)+180)%360-180)*np.cos(np.deg2rad(tap.oid.map(hosts.dec))),tap.dec-tap.oid.map(hosts.dec))*3600
    tap=tap.sort_values("separation").drop_duplicates(["oid","pid"])
    tap_count=len(tap)
    joined=packet_visits.merge(tap,left_on=["oid","pid","packet_candid"],right_on=["oid","pid","parent_candid"],suffixes=("_raw","_tap"))
    good=joined[(joined.procstatus_raw==0)&joined.mag.between(0,40)&joined.e_mag.gt(0)&joined.forcediffimfluxunc.gt(0)&joined.forcediffimflux.ne(0)]
    mag_flux=10**(.4*(good.magzpsci_raw-good.mag))
    audit=pd.DataFrame(dict(oid=good.oid,pid=good.pid,packet_candid=good.packet_candid,raw_sign=np.sign(good.forcediffimflux),tap_sign=good.isdiffpos,
              amplitude_ratio=mag_flux/abs(good.forcediffimflux),sigma_ratio=mag_flux*good.e_mag*np.log(10)*.4/good.forcediffimfluxunc))
    csv(audit,"acquisition/raw_tap_crosscheck.csv.gz")
    agree=(audit.raw_sign==audit.tap_sign)&audit.amplitude_ratio.between(.98,1.02)&audit.sigma_ratio.between(.98,1.02)
    # A failed archive-level flux calibration disables the magnitude reconstruction.
    use_tap=len(audit)>=100 and agree.mean()>=.99
    scale=10**(.4*(27.5-raw.magzpsci))
    raw["flux"]=raw.forcediffimflux*scale;raw["error"]=raw.forcediffimfluxunc*scale;raw["source"]="native packet"
    sources=[raw]
    if use_tap:
        tap=tap[tap.mag.between(0,40)&tap.e_mag.gt(0)&tap.isdiffpos.isin([-1,1])&tap.dubious.eq(False)].copy()
        amp=10**(.4*(27.5-tap.mag))
        tap["flux"]=amp*tap.isdiffpos;tap["error"]=amp*tap.e_mag*.4*np.log(10);tap["source"]="validated TAP magnitude"
        sources.append(tap)
    combined=pd.concat(sources,ignore_index=True)
    ok=(combined.separation<=3)&combined.procstatus.eq(0)&combined.programid.eq(1)&combined.magzpsci.between(20,32)&combined.error.gt(0)&np.isfinite(combined.flux)&np.isfinite(combined.error)
    usable=combined[ok].drop_duplicates(["oid","pid"]).copy()
    if len(raw) and usable.empty:raise ValueError("No usable visits after native quality filtering; inspect processing codes and coordinate units")
    print("Matched native/TAP",len(audit),"quality-accepted visits",len(usable),flush=True)
    calib=np.hypot(usable.magzpsciunc.fillna(0.),usable.magzpscirms.fillna(0.))*.4*np.log(10)*usable.flux
    usable["error"]=np.hypot(usable.error,calib)
    csv(usable[["oid","pid","mjd","fid","rfid","source","flux","error","magzpsci","magzpsciunc","magzpscirms","procstatus","distnr","magnr","sciinpseeing"]],"acquisition/accepted_visits.csv.gz")
    forced={};groups=[];logs=[]
    for oid,g in usable.groupby("oid"):
        d=curves[oid]["full"]
        a,ls=calibrate(g,d);forced[oid]=a
        logs.extend([dict(object_id=oid,**row) for row in ls])
    for oid,h in hosts.iterrows():
        d=curves[oid]["full"];f=forced.get(oid,EMPTY);c=combine(d,f)
        reference=d if len(d) else f
        peak=reference[np.argmax(reference[:,2]-reference[:,3]),0] if len(reference) else np.nan
        def phase(a,lo,hi):
            delta=a[:,0]-peak
            return len(np.unique(np.floor(a[(delta>=lo)&(delta<hi),0])))
        groups.append(dict(object_id=oid,sample=h["sample"],truth=h.truth,A=len(d),B=len(f),C=len(c),
                           A_pre_nights=phase(d,-120,-10),C_pre_nights=phase(c,-120,-10),
                           A_tail_nights=phase(d,30,180),C_tail_nights=phase(c,30,180),
                           new_nights=len(set(np.floor(c[:,0]))-set(np.floor(d[:,0]))),
                           negative=int((f[:,2]<0).sum()),weak=int((abs(f[:,2])<3*f[:,3]).sum()),A_qualified=h.eligible,
                           C_qualified=bool(h.eligible or (len(f)>0 and qualify(c)[1]))))
    joblib.dump(forced,CACHE/"forced_curves.joblib",compress=2)
    csv(pd.DataFrame(logs),"acquisition/baselines.csv.gz")
    csv(pd.DataFrame(groups),"acquisition/coverage.csv.gz")
    csv(pd.DataFrame([dict(raw_visits=len(raw),tap_visits=tap_count,paired=len(audit),agree=agree.mean(),tap_admitted=use_tap,
          retained=len(usable),in_window=sum(len(v) for v in forced.values()))]),"acquisition/sources.csv")


if __name__=="__main__":run()
