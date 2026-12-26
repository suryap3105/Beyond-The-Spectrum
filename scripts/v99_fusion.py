"""Raw and training representations share their column order and physical measurements."""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from v98_features import draws,NAMES
from v98_legacy import values
from v99_censored import intervals
from v99_phase_clock import clock
from v99_photometry import merged,observed
from v99_protocol import ROOT,CACHE,CACHE98,V98

def summary(v):
    v=np.where(np.isfinite(v),v,np.nan)
    ordered=np.sort(v,axis=0);counts=np.isfinite(v).sum(axis=0)
    ranks=np.outer([.16,.25,.5,.75,.84],(counts-1).clip(0))
    lo=np.floor(ranks).astype(int);hi=np.ceil(ranks).astype(int)
    cols=np.arange(v.shape[1]);q=ordered[lo,cols]+(ranks-lo)*(ordered[hi,cols]-ordered[lo,cols])
    return np.concatenate([q[2],q[0],q[4],q[3]-q[1],np.isfinite(v).mean(axis=0)]).astype("f4")

def phase_block(a,r,correlated):
    v=clock(a,r.redshift,r.MWEBV,correlated=correlated)
    # Absolute calendar dates identify observing campaigns; the head receives only relative measures.
    return summary(v[:,1:]),intervals(v)

def legacy_vector(oid,r,d,cols):
    frame=values(oid,r,d,"full")
    return np.array([frame.get(c,np.nan) for c in cols],dtype="f4")

def raw_physics(oid,r,d,f,cols):
    u=merged(d,f); marginal=u[:,:4].copy();marginal[:,3]=np.hypot(u[:,3],u[:,5])
    out=dict(A=draws(d,r.redshift,r.MWEBV),N=draws(d,np.nan,r.MWEBV),C=draws(marginal,r.redshift,r.MWEBV),
             L=legacy_vector(oid,r,d,cols))
    out["D"],out["DB"]=phase_block(observed(d),r,False)
    for key,corr in [("U",True),("I",False)]:
        if len(f):out[key],out[key+"B"]=phase_block(u,r,corr)
        else:out[key],out[key+"B"]=out["D"],out["DB"]
    return out

def physics():
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id");visits=joblib.load(CACHE/"visits.joblib")
    hist=pd.read_csv(V98/"lineage/parents.csv").set_index("object_id")
    legacy=pd.read_pickle(CACHE98/"bank/legacy_full.pkl.gz")
    old={}
    for key,file in [("A","A_full"),("N","A_unknown_z"),("C","C_full")]:
        with np.load(CACHE98/"bank"/(file+".npz")) as a:old[key]=a["features"]
    original=hist.index.get_indexer(h.index);records=[]
    for k,(oid,r) in enumerate(h.iterrows()):
        d,f=visits[oid];idx=original[k]
        if idx<0:
            record=raw_physics(oid,r,d,f,legacy.columns)
        else:
            record={j:old[j][idx] for j in old};record["L"]=legacy.loc[oid].to_numpy(dtype="f4")
            record["D"],record["DB"]=phase_block(observed(d),r,False)
            u=merged(d,f)
            if len(f):
                marginal=u[:,:4].copy();marginal[:,3]=np.hypot(u[:,3],u[:,5]);record["C"]=draws(marginal,r.redshift,r.MWEBV)
            for name,corr in [("I",False),("U",True)]:
                record[name],record[name+"B"]=phase_block(u,r,corr) if len(f) else (record["D"],record["DB"])
        records.append(record)
        if k%1000==0:print("Physical parents",k,flush=True)
    bank={key:np.stack([r[key] for r in records]).astype("f4") for key in records[0]}
    bank.update(ids=h.index.to_numpy(str),legacy_columns=list(legacy.columns))
    tmp=CACHE/"physics.partial";joblib.dump(bank,tmp,compress=1);tmp.replace(CACHE/"physics.joblib")

def posterior_record(result):
    out=np.full((128,14),np.nan,dtype="f4");meta=np.full(3,np.nan)
    if result is not None:
        meta=[float(result["max_flux"]),float(result["median_chisq"]),float(result["n_equal"])]
        if np.isfinite(meta).all() and meta[0]>0 and meta[1]<=1.2:
            out[:]=result["draws"][:128]
    return out,meta

def posterior():
    from v99_posterior import path_for
    h=pd.read_csv(ROOT/"lineage/parents.csv");a=[];b=[]
    for oid in h.object_id:
        p=path_for(oid)
        if p.exists():
            with np.load(p) as f:x,m=posterior_record(f)
        else:x,m=posterior_record(None)
        a.append(x);b.append(m)
    tmp=CACHE/"posterior.partial";joblib.dump((np.stack(a),np.asarray(b)),tmp,compress=2);tmp.replace(CACHE/"posterior.joblib")

def physical_redshift(bank,regime):
    if regime=="full":return bank["A"]
    if regime=="none" or regime=="explicit":return bank["N"]
    absidx=[NAMES.index(b+"_absolute_peak") for b in "gr"]
    if regime=="dilation":
        a=bank["A"].copy();a[:,:,absidx]=bank["N"][:,:,absidx]
    else:
        a=bank["N"].copy();a[:,:,absidx]=bank["A"][:,:,absidx]
    return a

def features(bank,post,meta,h,regime):
    from astropy.cosmology import Planck13
    a=physical_redshift(bank,regime)
    lum=regime in ("full","luminosity")
    z=h.redshift.to_numpy(float);ok=z>0
    mag=np.full(len(h),np.nan);p=meta[:,0]>0
    mag[p]=26.3-2.5*np.log10(meta[p,0])
    if lum:
        mag[ok]+= -Planck13.distmod(z[ok]).value+2.5*np.log10(1+z[ok]);mag[~ok]=np.nan
    zfeat=z if regime in ("full","explicit") else np.full(len(h),np.nan)
    sp=np.delete(post,3,axis=2)
    summaries=[];corr=[]
    for i,(av,sv) in enumerate(zip(a,sp)):
        summaries.append(np.r_[summary(av),summary(sv)])
        corr.append([np.corrcoef(post[i,:,x],post[i,:,y])[0,1] if np.isfinite(post[i]).all() and np.std(post[i,:,x])>0 and np.std(post[i,:,y])>0 else np.nan for x,y in [(2,5),(4,11)]])
    sa=np.stack(summaries);n=a.shape[2];m=sp.shape[2]
    base=np.column_stack([sa[:,:n],sa[:,5*n:5*n+m],zfeat,mag])
    quant=np.column_stack([sa,zfeat,mag,meta[:,1:],np.isfinite(sp[:,0,0])])
    return dict(F1=base.astype("f4"),F2=quant.astype("f4"),F3=np.column_stack([quant,corr]).astype("f4"),a=a,sp=sp,z=zfeat,mag=mag)

if __name__=="__main__":
    import sys
    for stage in sys.argv[1:]:{"physics":physics,"posterior":posterior}[stage]()
