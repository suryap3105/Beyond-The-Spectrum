"""Superphot+ joint posterior refits using its released ZTF priors, likelihood and dynesty settings."""
import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from dynesty import NestedSampler
from scipy.special import ndtr, ndtri

sys.path.insert(0,str(Path("runs/v98-numerics").resolve()))
from numba import njit
from v98_protocol import CACHE, ROOT, SEED, csv, sha

DEST=CACHE/"posteriors"
PRIORS=Path("runs/superphot-plus-source/src/superphot_plus/surveys/ztf.yaml")


@lru_cache(None)
def parameters():
    prior=yaml.safe_load(PRIORS.read_text())["priors"]
    assert prior["reference_band"]=="r" and prior["band_order"]=="rg"
    keys=["amp","beta","gamma","t_0","tau_rise","tau_fall","extra_sigma"]
    return np.array([[prior["bands"][b][k][n] for n in ["clip_a","clip_b","mean","std"]] for b in "rg" for k in keys])


@njit(cache=True)
def likelihood(x,t,g,f,e,maximum,chisq=False):
    if x[6]+x[13]>-.8 and not chisq:return -np.inf
    total=0.
    for band in range(2):
        amp=maximum*10**x[0]
        beta=x[1]; gamma=10**x[2]; epoch=x[3]
        rise=10**x[4]; fall=10**x[5]
        scatter=(np.max(f[g==0]) if chisq else maximum)*10**x[6]
        if band:
            amp*=10**x[7]; beta*=10**x[8]; gamma*=10**x[9]; epoch+=x[10]
            rise*=10**x[11];fall*=10**x[12];scatter*=10**x[13]
        if not chisq and (beta*(gamma+fall)>1 or np.exp(-gamma/rise)*(1./rise-beta-beta*gamma/rise)>beta):return -np.inf
        for i in range(len(t)):
            if g[i]!=band:continue
            phase=t[i]-epoch
            shape=(1.-beta*phase) if phase<gamma else (1.-beta*gamma)*np.exp((gamma-phase)/fall)
            pred=amp*shape/(1.+np.exp(-phase/rise))
            variance=e[i]**2+scatter**2
            residual=(pred-f[i])**2/variance
            total+=residual if chisq else -.5*(np.log(2.*np.pi*variance)+residual)
    return total/len(t) if chisq else total


def prepare(a,ebv):
    # The upstream magnitude importer uses unsigned observed PSF amplitudes, extinction,
    # a 26.3 flux zeropoint and a reference-peak-centered epoch. PHASE retains its signs.
    isg=a[:,1]==0
    scale=10**(.4*(26.3-27.5+np.where(isg,3.30,2.29)*ebv))
    f,e=np.abs(a[:,2])*scale,a[:,3]*scale
    i=np.flatnonzero(~isg)[np.argmax((f-e)[~isg])]
    return a[:,0]-a[i,0],isg.astype(np.int64),f,e,float(f[i]-e[i])


def transform_args(t,g,f,e):
    pars=parameters().copy()
    i=np.flatnonzero(g==0)[np.argmax((f-e)[g==0])]
    pars[3,:3]+=t[i]
    a,b,mean,std=pars.T
    lo=ndtr((a-mean)/std);span=ndtr((b-mean)/std)-lo
    return mean,std,lo,span


def fit_curve(oid,a,ebv):
    if not len(a) or len(np.unique(a[:,1]))<2:return None
    t,g,f,e,maximum=prepare(a,ebv)
    if maximum<=0:return None
    mean,std,lo,span=transform_args(t,g,f,e)
    def transform(u):
        return mean+std*ndtri(np.clip(lo+u*span,1e-300,1.-1e-16))
    def logl(x):return likelihood(x,t,g,f,e,maximum)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256((str(SEED)+oid).encode()).digest()[:8],"little"))
    sampler=NestedSampler(logl,transform,14,sample="rwalk",bound="single",nlive=50,rstate=rng)
    sampler.run_nested(maxiter=5000,dlogz=.4,print_progress=False)
    equal=sampler.results.samples_equal(rstate=rng)
    chis=np.array([likelihood(x,t,g,f,e,maximum,True) for x in equal])
    ix=rng.choice(len(equal),min(128,len(equal)),replace=False)
    return dict(draws=equal[ix],max_flux=maximum,median_chisq=np.median(chis),
                n_equal=len(equal),logz=sampler.results.logz[-1])


def sample(job):
    oid,a,ebv=job
    dest=DEST/(oid+".npz")
    if dest.is_file():return oid
    result=fit_curve(oid,a,ebv)
    if result is None:return oid
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as file:
        np.savez_compressed(file,**result)
    tmp.replace(dest)
    return oid


def run(workers,limit):
    DEST.mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(ROOT/"lineage/parents.csv").query("eligible").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    order=sorted(h.index,key=lambda s:hashlib.sha256(s.encode()).digest())
    jobs=[(i,curves[i]["full"],h.at[i,"MWEBV"]) for i in order if not (DEST/(i+".npz")).exists()]
    if limit:jobs=jobs[:limit]
    print("posterior refits",len(jobs),flush=True)
    if not jobs:return
    sample(jobs[0])
    with ProcessPoolExecutor(workers) as pool:
        for n,_ in enumerate(pool.map(sample,jobs[1:],chunksize=1)):
            if n%100==0:print("posterior parents",n+2,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--limit",type=int)
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    if not args.audit:run(args.workers,args.limit)
    if not args.limit:
        h=pd.read_csv(ROOT/"lineage/parents.csv").query("eligible").set_index("object_id")
        curves=joblib.load(CACHE/"curves.joblib")
        records=[]
        for oid,r in h.iterrows():
            path=DEST/(oid+".npz")
            if not path.exists():
                if prepare(curves[oid]["full"],r.MWEBV)[-1]>0:raise FileNotFoundError(path)
                records.append(dict(object_id=oid,sample=r["sample"],status="invalid r reference"))
                continue
            with np.load(path) as d:
                if len(d["draws"])!=128 or not np.isfinite(d["draws"]).all():raise ValueError("Invalid joint draws "+oid)
                chi=float(d["median_chisq"])
                records.append(dict(object_id=oid,sample=r["sample"],status="accepted" if chi<=1.2 else "fit quality",
                           equal_draws=int(d["n_equal"]),median_chisq=chi,sha256=sha(path)))
        csv(pd.DataFrame(records),"baseline_reproduction/posterior_inventory.csv.gz")
