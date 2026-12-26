"""Signed calibrated measurements, censored limits and competing light-curve profiles."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import log_ndtr, softmax
from scipy.stats import t as student_t

def log_likelihood(f, model, error, *, upper=None, systematic=0., covariance=None, robust=False):
    f,model,error=np.broadcast_arrays(np.asarray(f,float),np.asarray(model,float),np.asarray(error,float))
    if not (np.isfinite([f,model,error]).all() and (error>0).all() and np.isfinite(systematic).all() and np.all(np.asarray(systematic)>=0)):
        raise ValueError("Invalid calibrated measurement")
    sd=np.hypot(error,systematic)
    upper=np.zeros(f.shape,bool) if upper is None else np.asarray(upper,bool)
    if covariance is not None:
        if upper.any() or robust: raise ValueError("Joint censoring or correlated robust law requires a separate likelihood")
        c=np.asarray(covariance,float)+np.diag(sd**2)
        if not np.allclose(c,c.T): raise ValueError("Asymmetric covariance")
        ch=cho_factor(c,lower=True)
        return -.5*((f-model)@cho_solve(ch,f-model)+2*np.log(np.diag(ch[0])).sum()+f.size*np.log(2*np.pi))
    x=(f-model)/sd
    terms=student_t.logpdf(x,4)-np.log(sd) if robust else -.5*x*x-np.log(sd*np.sqrt(2*np.pi))
    return np.where(upper,student_t.logcdf(x,4) if robust else log_ndtr(x),terms).sum()

def gls(f,h,error,covariance=None):
    f,h,error=map(lambda a:np.asarray(a,float),(f,h,error))
    if not (f.shape==h.shape==error.shape and np.isfinite([f,h,error]).all() and (error>0).all()):
        raise ValueError("Invalid template experiment")
    wh=h/error**2 if covariance is None else cho_solve(cho_factor(np.diag(error**2)+covariance),h)
    prec=wh@h
    if prec<=0: raise ValueError("Unidentified amplitude")
    return (wh@f)/prec,1/np.sqrt(prec)

RISE=np.array([4.,12.,29.])
FALL=np.array([8.,23.,58.])
def profile(dt,r,f,kind):
    s=np.where(dt<0,r,f)
    shape=np.exp(-.5*(dt/s)**2)
    plateau=np.exp(-.5*(np.where(dt<0,dt/r,np.maximum(dt-18,0)/f))**2)
    second=shape+.65*np.exp(-.5*((dt-28)/7)**2)
    shoulder=shape+.30*np.exp(-.5*((dt-20)/9)**2)
    return np.choose(kind,[shape,plateau,second,shoulder])

def fit_curve(t,flux,error):
    """Empirical amplitude scale, half-normal prior, analytic marginal likelihood over amplitude."""
    if not len(t): return None
    origin=t[np.argmax(flux/error)]
    # Include the observed span, both boundary hypotheses and local peak offsets.
    centers=np.unique(np.r_[origin+np.array([-15.,-6.,0.,6.,15.]),np.quantile(t,[0,.25,.5,.75,1])])
    center,r,f,kind=[a.ravel() for a in np.meshgrid(centers,RISE,FALL,np.arange(4),indexing="ij")]
    dt=t[None,:]-center[:,None]
    m=profile(dt,r[:,None],f[:,None],kind[:,None])
    precision=1/error**2
    amplitude_scale=max(np.max(abs(flux)),np.median(error))*3
    v=1/(m**2@precision+amplitude_scale**-2)
    mu=v*(m@(flux*precision))
    sd=np.sqrt(v)
    a=mu/sd
    logw=.5*a*a+np.log(sd/amplitude_scale)+log_ndtr(a)
    w=softmax(logw)
    mills=np.exp(-.5*a*a-.5*np.log(2*np.pi)-log_ndtr(a))
    pos=mu+sd*mills
    cond_var=v*np.maximum(0,1-mills*(a+mills))
    def moment(x,extra=0):
        mean=w@x
        return mean,np.sqrt(max(0,w@((x-mean)**2+extra)))
    amp,ae=moment(pos,cond_var)
    mid,me=moment(center)
    evidence=float(np.logaddexp.reduce(logw)-np.log(len(w))+np.log(2))
    return dict(amp=amp,amp_err=ae,mid=mid,mid_err=me,rise=moment(r),fall=moment(f),
                width=moment(np.sqrt(2*np.log(2))*(r+f)),asym=moment((f-r)/(f+r)),
                kinds=np.bincount(kind,weights=w,minlength=4),logbf=evidence,
                fitted=(w*pos)@m, slope_pre=moment(pos/r),slope_post=moment(-pos/f),
                residual=np.sqrt(np.mean(((flux-(w*pos)@m)/error)**2)))

if __name__=="__main__":
    from v97_common import need,dump
    need("audit_verified.json")
    rng=np.random.default_rng(9701); h=np.ones(25); e=np.ones(25)
    estimates=np.array([gls(rng.normal(1,1,25),h,e)[0] for _ in range(3000)])
    dump(dict(injections=len(estimates),true_amplitude=1,empirical_mean=estimates.mean(),empirical_sd=estimates.std(),
              analytic_sd=gls(h,h,e)[1],fraction_with_positive_95_lower_bound=(estimates>1.96/5).mean()),"injection_control.json")
