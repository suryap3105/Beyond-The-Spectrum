"""Flux-space reconstruction and the phase-matched chromatic feature bank."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr,ndtri
from astropy.cosmology import Planck18

EDGES=np.array([-15.,-5.,5.,15.,30.,50.,80.])
GRID=np.arange(-54.,165.,2.)
DRAWS=32
NAMES=(["M_r","red_fade","red_late","red_width"]+
       [f"{p}_C{j}" for p in ("gr","ri","iz") for j in range(6)]+
       [f"{p}_S{j}" for p in ("gr","ri","iz") for j in (1,2,3,4)]+
       ["ri_curvature","red_curvature","lag_ir"])
GROUPS=(["shape"]*4+["color"]*18+["gradient"]*12+["timing"]*3)


def response_parameters(curves):
    """Photon-weighted log wavelength for a locally power-law AB continuum."""
    logwave={}; extinction={}
    for name,p in curves.groupby("profile"):
        w,t=p.wavelength.to_numpy(float),p.transmission.to_numpy(float)
        weight=np.maximum(t,0)/w
        norm=np.trapz(weight,w)
        logwave[name]=np.trapz(weight*np.log(w),w)/norm
        # CCM89 optical polynomial evaluated inside each response, R_V=3.1.
        y=1e4/w-1.82
        a=np.polynomial.polynomial.polyval(y,[1,.17699,-.50447,-.02427,.72085,.01979,-.77530,.32999])
        b=np.polynomial.polynomial.polyval(y,[0,1.41338,2.28305,1.07233,-5.38434,-.62251,5.30260,-2.09002])
        extinction[name]=np.trapz(weight*(3.1*a+b),w)/norm
    return logwave,extinction


def posterior(group,epoch,z,rng):
    t=(group.mjd.to_numpy()-epoch)/(1+z)
    f,e=group.flux.to_numpy(),group.error.to_numpy()
    # Combine repeated visits within an observer night by inverse variance.
    _,k=np.unique(np.floor(group.mjd.to_numpy()),return_inverse=True)
    w=1/e**2; total=np.bincount(k,weights=w)
    t,f,e=np.bincount(k,weights=t*w)/total,np.bincount(k,weights=f*w)/total,total**-.5
    scale=max(np.percentile(abs(f),85),np.median(e),1e-6)
    f,e=f/scale,e/scale
    def kernel(x):
        return np.exp(-.5*(x/10.)**2)
    cov=kernel(t[:,None]-t)
    cov.flat[::len(t)+1]+=e**2+.025**2
    factor=cho_factor(cov)
    cross=kernel(GRID[:,None]-t)
    mean=cross@cho_solve(factor,f)
    pcov=kernel(GRID[:,None]-GRID)-cross@cho_solve(factor,cross.T)
    chol=np.linalg.cholesky((pcov+pcov.T)/2+np.eye(len(GRID))*1e-8)
    curves=scale*(mean+rng.normal(size=(DRAWS,len(GRID)))@chol.T)
    delta=GRID[:,None]-t
    left=np.where(delta>=0,delta,np.inf).min(1); right=np.where(delta<=0,-delta,np.inf).min(1)
    support=(np.minimum(left,right)<=4)&((left+right<=14)|(np.minimum(left,right)<=1.5))
    support &= mean>=2*np.sqrt(np.maximum(pcov.diagonal(),0))
    return curves,support,t


def peak_times(curves,support):
    inside=support&(GRID>=-36)&(GRID<=38)
    if not inside.any(): return np.zeros(len(curves)),np.full(len(curves),False)
    idx=np.argmax(np.where(inside,curves,-np.inf),axis=1)
    bracket=np.array([np.any(inside&(GRID<k-2)) and np.any(inside&(GRID>k+2)) for k in GRID[idx]])
    return GRID[idx],bracket


def bounded_normal(rng,mean,sd,lo):
    a=ndtr((lo-mean)/sd)
    return mean+sd*ndtri(a+(1-a)*rng.uniform(.0001,.9999,DRAWS))


def extract(p,h,responses):
    """Return paired fixed/marginalized draws and observed coverage for one object."""
    rng=np.random.default_rng(714029)
    z=float(h.redshift); zsd=max(.001,float(h.zerr))
    draws={}; supports={}; nights={}
    for b,g in sorted(p.groupby("band")):
        draws[b],supports[b],nights[b]=posterior(g,h.epoch,z,rng)
    if "r" not in draws:
        raise ValueError("A native r observation is required for registration")
    ref,bracket=peak_times(draws["r"],supports["r"])
    # At a censored boundary allow the true maximum to fall outside observed phases.
    rt=nights["r"]
    if not supports["r"].any():
        ref=rng.normal(0,10,DRAWS)
    else:
        ref+=np.where(bracket,0,np.where(abs(ref-rt.min())<abs(ref-rt.max()),-1,1)*abs(rng.normal(0,8,DRAWS)))
    zd=bounded_normal(rng,z,zsd,.0001)
    esd=max(.01,h.ebverr,.16*h.MWEBV)
    mw=bounded_normal(rng,h.MWEBV,esd,0)
    host=np.minimum(.5,abs(rng.normal(0,.12,DRAWS)))
    logwave,ext=responses
    wave={b:("mds_"+b if h.system=="ps1" else b if b in ("B","V") else
             ("csp_" if h.system=="csp" else "sloan_")+b) for b in draws}
    mu=Planck18.distmod(zd).value
    fixed_mu=Planck18.distmod(z).value
    idx={k:j for j,k in enumerate(NAMES)}
    result=[]
    for fixed in (True,False):
        data=np.full((DRAWS,len(NAMES)),np.nan)
        for s in range(DRAWS):
            anchor=np.median(ref) if fixed else ref[s]
            phase=(GRID-anchor)*(1+z)/(1+(z if fixed else zd[s]))
            mag={}
            for b,v in draws.items():
                ok=supports[b]&(v[s]>0)
                m=np.full(len(GRID),np.nan)
                dust=h.MWEBV if fixed else mw[s]+host[s]
                m[ok]=27.5-2.5*np.log10(v[s,ok])-ext[wave[b]]*dust
                mag[b]=m
            r=mag["r"]
            def avg(v,lo,hi):
                sel=(phase>=lo)&(phase<hi)
                valid=sel&np.isfinite(v)
                if valid.sum()<2 or valid.sum()<.5*sel.sum(): return np.nan
                return np.mean(v[valid])
            def val(name,v): data[s,idx[name]]=v
            peak=avg(r,-5,5); late=avg(r,30,50)
            val("M_r",peak-(fixed_mu if fixed else mu[s]))
            val("red_fade",avg(r,15,30)-peak);val("red_late",late-peak)
            # Width requires observed crossings on both sides of the sampled maximum.
            if np.isfinite(peak):
                brighter=np.where(np.isfinite(r)&(r<=peak+.75)&(abs(phase)<65))[0]
                if len(brighter)>1:
                    a,b=brighter[[0,-1]]
                    if (phase[a]<0<phase[b] and np.any(np.isfinite(r[:a])&(r[:a]>peak+.75)&(phase[:a]>=phase[a]-8)) and
                        np.any(np.isfinite(r[b+1:])&(r[b+1:]>peak+.75)&(phase[b+1:]<=phase[b]+8))):
                        val("red_width",phase[b]-phase[a])
            missing=np.full(len(r),np.nan)
            # Reconstruct local AB continuum slopes, retaining native B and V identities.
            # For BVri, interpolate the blue continuum to the PS1 g response moment.
            if "g" in mag: blue=mag["g"]
            elif "B" in mag and "V" in mag:
                frac=(logwave["mds_g"]-logwave["B"])/(logwave["V"]-logwave["B"])
                blue=mag["B"]+frac*(mag["V"]-mag["B"])
            else: blue=missing
            i=mag.get("i",missing)
            scl=(logwave["mds_i"]-logwave["mds_r"])/(logwave[wave.get("i","mds_i")]-logwave[wave["r"]])
            slope=(i-r)/(logwave[wave.get("i","mds_i")]-logwave[wave["r"]])
            red_ref=r if h.system=="ps1" else r+slope*(logwave["mds_r"]-logwave[wave["r"]])
            colors={"gr":blue-red_ref,"ri":(r-i)*scl,"iz":i-mag.get("z",missing)}
            for pair,color in colors.items():
                for j,(a,b) in enumerate(zip(EDGES,EDGES[1:])):
                    val(f"{pair}_C{j}",avg(color,a,b))
                    if j in (1,2,3,4):
                        valid=(phase>=a)&(phase<b)&np.isfinite(color)
                        if valid.sum()>=3 and np.ptp(phase[valid])>=(b-a)/2:
                            val(f"{pair}_S{j}",np.polyfit(phase[valid],color[valid],1)[0])
            for v,key in [(r,"red_curvature"),(colors["ri"],"ri_curvature")]:
                v0,v1,v2=avg(v,0,10),avg(v,15,25),avg(v,30,40)
                val(key,(v0-2*v1+v2)/225)
            if "i" in draws:
                it,ib=peak_times(draws["i"][s:s+1],supports["i"])
                rr,rb=peak_times(draws["r"][s:s+1],supports["r"])
                if ib[0] and rb[0]: val("lag_ir",(it[0]-rr[0])*(1+z)/(1+(z if fixed else zd[s])))
        result.append(data)
    return result,dict(n_visits=len(p),negative_flux=int((p.flux<0).sum()),phase_sd=np.std(ref),
        bracket_fraction=np.mean(bracket),filters="".join(sorted(draws)),peak_mjd=h.epoch+np.median(ref)*(1+z))
