"""One smoothed physical-peak clock, measurement draws, and bracketed morphology."""
import numpy as np
from v98_features import njit, nearby, seed
from v99_photometry import perturb
NAMES=["peak_mjd","snr_epoch_minus_peak","peak_bracket_days","r_anchor","g_peak_mag","r_peak_mag",
       "r_rise_lo","r_rise_hi","r_fall_lo","r_fall_hi","r_width_lo","r_width_hi",
       "r_dm15","r_dm30","r_shoulder","r_tail45","colour_0","colour_15","colour_gradient",
       "r_plateau_slope","r_asymmetry","colour_lo","colour_hi","pre_coverage","tail_coverage"]

@njit(cache=True)
def crossing(t,f,peak,level,step):
    i=peak
    while 0<=i+step<len(t):
        j=i+step
        if abs(t[j]-t[i])>12:break
        if f[j]<=level:
            return abs(t[i]-t[peak]),abs(t[j]-t[peak])
        i=j
    return abs(t[i]-t[peak]),np.inf

@njit(cache=True)
def shape(t,b,err,flux,z,dm):
    out=np.full((len(flux),25),np.nan)
    for k in range(len(flux)):
        f=flux[k];idx=np.flatnonzero(b==1)
        if len(idx)<2 or np.sum(f[idx]>2*err[idx])<2:idx=np.flatnonzero(b==0)
        if len(idx)<2 or np.sum(f[idx]>2*err[idx])<2:continue
        ts=t[idx];fs=f[idx];es=err[idx];smooth=np.zeros(len(idx))
        for i in range(len(idx)):
            delta=(ts-ts[i])/2.
            w=np.exp(-.5*delta**2)/es**2
            w[np.abs(delta)>2]=0.
            smooth[i]=np.sum(w*fs)/np.sum(w)
        peak=np.argmax(smooth);p=ts[peak];stretch=1.+z
        if smooth[peak]<=0:continue
        out[k,0]=p;out[k,1]=(t[np.argmax(f/err)]-p)/stretch
        if 0<peak<len(ts)-1:out[k,2]=(ts[peak+1]-ts[peak-1])/stretch
        out[k,3]=b[idx[peak]]
        relative=(t-p)/stretch;vals=np.full((2,6),np.nan);bands=np.array([0.,10.,15.,20.,30.,45.])
        uncertainty=np.full(2,np.nan)
        for band in (0,1):
            take=b==band
            if not take.any():continue
            tt=relative[take];ff=f[take];ee=err[take]
            for j,phase in enumerate(bands):vals[band,j]=nearby(tt,ff,ee,phase)
            uncertainty[band]=nearby(tt,ee,ee,0.)
            if vals[band,0]>0:out[k,4+band]=27.5-2.5*np.log10(vals[band,0])-dm
        if b[idx[peak]]==1:
            lo,hi=crossing(ts/stretch,smooth,peak,smooth[peak]*.5,-1)
            flo,fhi=crossing(ts/stretch,smooth,peak,smooth[peak]*.5,1)
            out[k,6:12]=np.array([lo,hi,flo,fhi,lo+flo,hi+fhi])
            if np.isfinite(hi+fhi) and lo+hi>0:out[k,20]=(flo+fhi)/(lo+hi)
        r=vals[1]
        for j,phase in [(12,2),(13,4)]:
            if r[phase]>0 and r[0]>0:out[k,j]=-2.5*np.log10(r[phase]/r[0])
        if r[0]>0:
            out[k,14]=(r[3]-(r[1]+r[4])*.5)/r[0];out[k,15]=r[5]/r[0]
        for j,phase in [(16,0),(17,2)]:
            if vals[0,phase]>0 and r[phase]>0:out[k,j]=-2.5*np.log10(vals[0,phase]/r[phase])
        out[k,18]=(out[k,17]-out[k,16])/15
        if r[1]>0 and r[5]>0:out[k,19]=-2.5*np.log10(r[5]/r[1])/35
        g0,r0=vals[0,0],r[0];eg,er=uncertainty
        if np.isfinite(g0+r0+eg+er) and g0+2*eg>0 and r0+2*er>0:
            out[k,21]=-2.5*np.log10((g0+2*eg)/(r0-2*er)) if r0>2*er else -np.inf
            out[k,22]=-2.5*np.log10((g0-2*eg)/(r0+2*er)) if g0>2*eg else np.inf
        out[k,23]=-relative.min();out[k,24]=relative.max()
    return out

def clock(a,z,ebv,correlated=True,n=24):
    from astropy.cosmology import Planck13
    if not len(a):return np.full((n,len(NAMES)),np.nan)
    # Time/band seed preserves the same noise realization when units change or bands are rescaled.
    rng=np.random.default_rng(seed(a[:,:2]))
    f=perturb(a,rng,n,correlated)
    dust=ebv+rng.normal(0,.01,n);dust[0]=ebv;f[0]=a[:,2]
    coef=np.where(a[:,1]==0,3.30,2.29)
    f*=10**(.4*dust[:,None]*coef)
    e=np.hypot(a[:,3],a[:,5])*10**(.4*ebv*coef)
    zz=float(z) if np.isfinite(z) and z>0 else 0.
    dm=float(Planck13.distmod(zz).value) if zz else 0.
    return shape(a[:,0],a[:,1],e,f,zz,dm)
