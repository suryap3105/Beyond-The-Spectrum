"""Joint measurement-error draws for native two-band morphology, colour and censored widths."""
import hashlib
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path("runs/v98-numerics").resolve()))
from numba import njit

DAYS=np.array([-15.,-10.,-5.,0.,5.,10.,15.,20.,30.,45.,60.])
BAND_NAMES=["log_peak","absolute_peak","rise_half","fall_half","FWHM","rise_lower_bound","fall_lower_bound",
            "pre_peak_span","post_peak_span","late_slope","plateau_slope","pre_peak_slope"]+["relative_"+str(int(d)) for d in DAYS]
NAMES=[b+"_"+n for b in "gr" for n in BAND_NAMES]+["g_minus_r_peak_epoch"]+["g_minus_r_"+str(int(d)) for d in DAYS]+["colour_slope_0_15","colour_slope_15_30"]


def seed(a):
    # Fixed across file formats and row ordering; replay tolerates CSV roundoff.
    return int.from_bytes(hashlib.sha256(np.round(a,5).astype("<f8").tobytes()).digest()[:4],"little")


@njit(cache=True)
def nearby(t,f,e,target):
    inside=np.abs(t-target)<=2.
    if inside.any():
        w=1./e[inside]**2
        return np.sum(w*f[inside])/w.sum()
    j=np.searchsorted(t,target)
    if j==0 or j==len(t) or t[j]-t[j-1]>10:return np.nan
    return f[j-1]+(f[j]-f[j-1])*(target-t[j-1])/(t[j]-t[j-1])


@njit(cache=True)
def trend(t,f,lo,hi):
    mask=(t>=lo)&(t<=hi)&(f>0)
    if mask.sum()<3 or np.ptp(t[mask])<5:return np.nan
    x=t[mask]-t[mask].mean()
    return (x*(-2.5*np.log10(f[mask]))).sum()/(x*x).sum()


@njit(cache=True)
def compute(a,z,ebv,dm,n,seed_value):
    np.random.seed(seed_value)
    width=12+len(DAYS)
    result=np.full((n,2*width+len(DAYS)+3),np.nan)
    stretch=1.+z if np.isfinite(z) and z>0 else 1.
    if len(a)==0:return result
    for k in range(n):
        # Shared extinction and distance perturbations preserve covariance within one draw.
        dust=ebv+(np.random.normal()*0.01 if k else 0.)
        dmod=dm+(np.random.normal()*.001*5/np.log(10)/max(z,.001) if k and np.isfinite(dm) else 0.)
        epoch=np.full(2,np.nan);peak=np.full(2,np.nan)
        visits=a[:,2].copy()
        if k:visits+=np.random.normal(0.,1.,len(a))*a[:,3]
        corrected=visits*(10**(.4*np.where(a[:,1]==0,3.30,2.29)*dust))
        for band in range(2):
            mask=a[:,1]==band
            if not mask.any():continue
            t=a[mask,0]/stretch;f=corrected[mask];e=a[mask,3]*10**(.4*(3.30 if band==0 else 2.29)*dust)
            sm=np.array([nearby(t,f,e,ti) for ti in t])
            reliable=(f>e*2)
            if not reliable.any():continue
            i=np.argmax(np.where(reliable,sm,-np.inf))
            if sm[i]<=0:continue
            epoch[band]=t[i];peak[band]=sm[i];t=t-t[i]
            out=result[k,band*width:(band+1)*width]
            out[0]=np.log10(peak[band]);out[1]=27.5-2.5*out[0]-dmod
            out[7]=-t.min();out[8]=t.max()
            for side in range(2):
                step=-1 if side==0 else 1
                j=i
                while 0<=j+step<len(t):
                    h=j+step
                    if abs(t[h]-t[j])>12:break
                    if sm[h]<=.5*peak[band]<sm[j]:
                        out[2+side]=abs(t[j]+(t[h]-t[j])*(.5*peak[band]-sm[j])/(sm[h]-sm[j]))
                        break
                    j=h
                if np.isnan(out[2+side]) and j!=i:out[5+side]=abs(t[j])
            out[4]=out[2]+out[3]
            out[9]=trend(t,f,35.,100.);out[10]=trend(t,f,10.,45.);out[11]=trend(t,f,-30.,-2.)
            for j in range(len(DAYS)):out[12+j]=nearby(t,f,e,DAYS[j])/peak[band]
        offset=2*width
        result[k,offset]=epoch[0]-epoch[1]
        if np.isnan(epoch[1]):continue
        for j in range(len(DAYS)):
            bands=np.full(2,np.nan)
            for band in range(2):
                mask=a[:,1]==band
                if mask.any():bands[band]=nearby(a[mask,0]/stretch,corrected[mask],a[mask,3],epoch[1]+DAYS[j])
            if np.min(bands)>0:result[k,offset+1+j]=-2.5*np.log10(bands[0]/bands[1])
        c=result[k,offset+1:offset+1+len(DAYS)]
        result[k,-2]=(c[6]-c[3])/15.;result[k,-1]=(c[8]-c[6])/15.
    return result


def draws(a,z,ebv,n=12):
    from astropy.cosmology import Planck13
    dm=Planck13.distmod(z).value if np.isfinite(z) and z>0 else np.nan
    return compute(a,float(z),float(ebv),dm,n,seed(a)).astype(np.float32)


def view(full,early,name):
    if name=="early":return early
    if name=="g_only":return full[full[:,1]==0]
    if name=="r_only":return full[full[:,1]==1]
    if name=="sparse":
        nights=np.floor(full[:,0])
        return full[np.isin(nights,np.unique(nights)[::2])]
    return full
