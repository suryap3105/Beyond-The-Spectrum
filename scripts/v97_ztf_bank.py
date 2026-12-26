"""Cache label-blind, native g/r representations and eligibility for each physical parent."""
from functools import lru_cache
import hashlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from v97_common import OUT, SEED
from v97_features import extract, interpolate,modulus
from v96_photometry import nightly,K
from v97_ztf_data import D,raw_file,measurements,available_ids
from threadpoolctl import threadpool_limits
BANK=D/"bank"
VIEWS=["full","unknown_z","early","sparse","g_only","r_only"]

def quality(p):
    from superphot_plus.import_utils import clip_lightcurve_end
    if p.empty:return p,False,"no valid g/r detections"
    # Upstream uses magnitude-derived amplitude in clipping and quality cuts. Match clipped visits to their original signs.
    t,f,e,b=clip_lightcurve_end(p.mjd.values,np.abs(p.flux.values),p.error.values,p.band.values)
    out=pd.DataFrame(dict(mjd=t,band=b,amp=f,error=e))
    q=p.assign(amp=abs(p.flux)).merge(out.drop_duplicates(),on=["mjd","band","amp","error"],validate="many_to_one").drop(columns="amp")
    reasons=[]
    for band in "gr":
        sel=b==band
        if (np.abs(f[sel]/e[sel])>3).sum()<5: reasons.append(band+"_five_detections")
        if not sel.any():continue
        if np.std(f[sel])<e[sel].mean():reasons.append(band+"_variability")
        if np.ptp(f[sel])<3*e[sel].mean():reasons.append(band+"_range")
    return q.sort_values("mjd"),not reasons,"|".join(reasons)

def make_views(full,allobs):
    nights=np.unique(np.floor(full.mjd))
    return dict(full=full,unknown_z=full,early=allobs[allobs.mjd<=allobs.mjd.min()+14],
                sparse=full[np.floor(full.mjd).isin(nights[::2])],g_only=full[full.band=="g"],r_only=full[full.band=="r"])

def physical(h,p):
    table=extract(h,p)
    # Foreground-corrected apparent magnitude, native contrast, normalized post-peak shape.
    # Interpolate only within supported gaps. Ratios across widely separated bands never enter.
    z=h.redshift;stretch=1+z if np.isfinite(z) and z>0 else 1.
    frame="rest" if stretch>1 else "observer"
    for band,(t,f,e) in nightly(p).items():
        i=np.argmax(f/e)
        if f[i]<=3*e[i]:continue
        coef={"g":3.30,"r":2.29}[band]
        def add(group,kind,name,v,se):
            if np.isfinite(v+se):table[band,group,kind,name]=v,se,4 if kind=="direct" else 2
        mag=27.5-2.5*np.log10(f[i])-coef*h.MWEBV
        add("brightness","direct","foreground_corrected_sample_mag",mag,np.hypot(K*e[i]/f[i],coef*h.ebverr))
        if stretch>1:
            dz=(modulus(z+.001)-modulus(max(z*.05,z-.001)))/2
            add("brightness","direct","distance_scaled_sample_mag",mag-modulus(z),np.hypot(dz,np.hypot(K*e[i]/f[i],coef*h.ebverr)))
        dt=(t-t[i])/stretch
        for day in (-15,-10,-5,5,10,15,20,30,45,60):
            x=interpolate(dt,f,e,day)
            if x:
                val,er,_,_=x
                add("rise" if day<0 else "decline","interpolated",frame+"_relative_day"+str(day),val/f[i],np.hypot(er/f[i],val*e[i]/f[i]**2))
        half=f[i]/2
        crossings=[]
        for side in (-1,1):
            ix=np.arange(i,-1,-1) if side<0 else np.arange(i,len(t))
            found=None
            for j,k in zip(ix,ix[1:]):
                if abs(dt[j]-dt[k])<=12 and f[j]-e[j]>half and f[k]+e[k]<half:
                    fraction=(half-f[j])/(f[k]-f[j])
                    value=abs(dt[j]+fraction*(dt[k]-dt[j]))
                    se=abs((dt[k]-dt[j])/(f[k]-f[j]))*np.sqrt((e[i]/2)**2+((1-fraction)*e[j])**2+(fraction*e[k])**2)
                    found=(value,se);break
            if found:add("width","direct",frame+("_left_half" if side<0 else "_right_half"),*found)
            crossings.append(found)
        if all(crossings):
            a,b=crossings
            add("width","direct",frame+"_FWHM",a[0]+b[0],a[1]+b[1])
    v={"|".join(k):float(x) for k,(x,er,l) in table.items() if k[1] not in ("reliability","quality")}
    err={"|".join(k):float(er) for k,(x,er,l) in table.items() if k[1] not in ("reliability","quality")}
    return v,err

@lru_cache(None)
def setup():
    import yaml
    from superphot_plus.samplers.licu_sampler import LiCuSampler
    from superphot_plus.surveys.fitting_priors import MultibandPriors
    cfg=yaml.safe_load(Path("runs/superphot-plus-source/src/superphot_plus/surveys/ztf.yaml").read_text())
    sampler=LiCuSampler()
    sampler.licu_kwargs=dict(algorithm="mcmc",mcmc_niter=128,lmsder_niter=None,ceres_niter=None,ceres_loss_reg=None)
    priors=MultibandPriors(**cfg["priors"])
    import reference_avocado as ref
    sys.path.append(str(Path("runs/avocado-env/Lib/site-packages").resolve()))
    ref.initialize()
    from avocado.instruments import band_central_wavelengths
    from v8_surface import throughput
    for b in "gr":
        w,t=throughput()["ztf_"+b]
        band_central_wavelengths["v8ztf"+b]=np.exp(np.trapz(np.log(w)*t/w,w)/np.trapz(t/w,w))
    return sampler,priors,ref

def refs(h,p):
    from superphot_plus.lightcurve import Lightcurve
    from avocado import AstronomicalObject
    sampler,priors,ref=setup()
    if p.empty:return {},{}
    i=(p.flux/p.error).idxmax();epoch=p.loc[i,"mjd"]
    known=np.isfinite(h.redshift) and h.redshift>0
    eb=h.MWEBV; z=h.redshift if known else np.nan
    scale=10**(.4*p.band.map({"g":3.30,"r":2.29})*eb)/10
    sp={}
    if all((p.band==b).sum()>=2 for b in "gr") and p.flux.max()>0:
        try:
            lc=Lightcurve((p.mjd-epoch).values,(p.flux*scale).values,(p.error*scale).values,p.band.values,name=h.object_id)
            if lc.find_max_flux(band=priors.reference_band)[0]<=0:
                raise ValueError("No positive reference-band flux scale for the LiCu amplitude bounds")
            arr=sampler.run_single_curve(lc,priors).samples[0]
            sp={"fit"+str(i):a for i,a in enumerate(arr) if np.isfinite(a)}
            for b in "gr":
                flux=(p.flux*scale)[p.band==b].max()
                if flux>0:sp["peak_"+b]=25-2.5*np.log10(flux)
            if known:sp["distance_modulus"]=modulus(z)
        except (ValueError,IndexError,ArithmeticError,RuntimeError):
            pass
        except BaseException as exc:
            # PyO3 exposes invalid optimizer bounds as a Rust panic, outside Exception.
            if type(exc).__name__!="PanicException" or type(exc).__module__!="pyo3_runtime":
                raise
    obs=pd.DataFrame(dict(time=p.mjd-epoch+60127.5,band="v8ztf"+p.band,flux=p.flux,flux_error=p.error)).reset_index(drop=True)
    meta=dict(object_id=h.object_id,host_specz=np.nan,host_photoz=z,host_photoz_error=h.zerr,mwebv=eb,ra=np.nan,decl=np.nan,ddf=False,redshift=np.nan,galactic=False)
    try:
        raw=ref.FEAT.extract_raw_features(AstronomicalObject(meta,obs))
        gp=ref.FEAT.select_features(pd.DataFrame([raw])).iloc[0].replace([np.inf,-np.inf],np.nan).dropna().to_dict()
    except (ValueError,IndexError,ArithmeticError,RuntimeError,KeyError,np.linalg.LinAlgError):gp={}
    return sp,gp

def one(args):
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    row=pd.Series(args);oid=row.object_id;path=BANK/(oid+".joblib")
    if path.is_file():return
    row["survey"]="ZTF"
    p=measurements(oid,row.ra,row.dec)
    if p.empty:p=pd.DataFrame(columns=["mjd","flux","error","band"]).astype({"mjd":float,"flux":float,"error":float})
    full,eligible,reason=quality(p)
    details=dict(eligible=eligible,reason=reason,n=len(full),nights=np.floor(full.mjd).nunique(),g=int((full.band=="g").sum()),r=int((full.band=="r").sum()))
    results={}
    training_only=row["sample"]=="supplement"
    if not training_only:setup()
    for name,v in make_views(full,p).items():
        if training_only and name!="full":continue
        if not eligible and name not in ("full","unknown_z"):continue
        h=row.copy()
        if name=="unknown_z":h.redshift=h.zerr=np.nan
        f,err=physical(h,v)
        if training_only:
            sp,gp={},{}
        elif name=="unknown_z":
            sp,gp=[d.copy() for d in results["full"][2:]]
            sp.pop("distance_modulus",None)
            for k in ("host_photoz","host_photoz_error","host_specz"):gp.pop(k,None)
        else:sp,gp=refs(h,v)
        results[name]=(f,err,sp,gp)
    vals=results["full"][0]
    details["hq"]=bool(eligible and details["nights"]>=8 and all(np.floor(full[full.band.eq(b)].mjd).nunique()>=3 for b in "gr") and np.ptp(full.mjd)>=12 and any("|colour|" in k for k in vals) and any("half" in k or "relative_day" in k for k in vals))
    tmp=path.with_suffix(".part")
    joblib.dump((details,results),tmp,compress=2);tmp.replace(path)

def run(workers):
    BANK.mkdir(exist_ok=True)
    h=pd.read_csv(D/"roster.csv").query("reason.isna()",engine="python")
    rows=h[["object_id","sample","ra","dec","redshift","zerr","MWEBV","ebverr"]].to_dict("records")
    completed={p.stem for p in BANK.glob("*.joblib")} & set(h.object_id)
    print("Resuming",len(completed),"cached objects of",len(rows),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            pending=[r for r in rows if r["object_id"] not in completed]
            complete=all((D/f).exists() for f in ("broker_requests.csv","supplement_requests.csv"))
            available=available_ids()
            ready=[r for r in pending if complete or r["object_id"] in available]
            if not ready:
                if not pending:break
                time.sleep(8);continue
            batch=ready if complete else ready[:200]
            for index,_ in enumerate(pool.map(one,batch,chunksize=1),start=1):
                if index%200==0:print(len(completed)+index,"/",len(rows),flush=True)
            completed.update(r["object_id"] for r in batch)
            print(len(completed),"/",len(rows),flush=True)
if __name__=="__main__":
    with threadpool_limits(1):run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
