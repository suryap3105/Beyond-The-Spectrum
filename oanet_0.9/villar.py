"""Observer-frame mean of Villar et al. (2019), equation 1. No class labels."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares

def mean(t,A,beta,t0,gamma,rise,fall):
    x=np.asarray(t,float)-t0
    return (A+beta*np.minimum(x,gamma))*np.exp(-np.maximum(x-gamma,0)/fall)*expit(x/rise)

@dataclass(frozen=True)
class Curve:
    status: str
    origin: float=np.nan
    span: float=np.nan
    params: tuple=()
    peak: float=np.nan
    peak_flux: float=np.nan
    residual: float=np.nan

    def value(self,day):
        t=day-self.origin
        if self.status!="ok" or t<0 or t>self.span:return np.nan
        return float(mean(t,*self.params))
    def features(self,stable=False):
        a,b,_,duration,rise,fall=self.params if self.status=="ok" else [np.nan]*6
        f=dict(duration=duration,rise=rise,decline=fall,peak_flux=self.peak_flux)
        if stable:
            for offset in (10,30):
                f["fractional_rate_"+str(offset)]=(self.value(self.peak+offset)/self.peak_flux-1)/offset
        else:
            f.update(amplitude=a,beta=b,chi2_red=self.residual,success=int(self.status=="ok"))
        return f

def fit(days,flux,error):
    t,y,s=(np.asarray(v,float) for v in (days,flux,error))
    if t.ndim!=1 or not (t.shape==y.shape==s.shape):raise ValueError("Band arrays must align")
    if not np.all(np.isfinite([t,y,s])) or np.any(s<=0) or np.any(y<=0):
        raise ValueError("Only clean positive detections are supported")
    if np.unique(t).size<7:return Curve("few_epochs")
    order=np.argsort(t,kind="stable")
    origin=float(t.min())
    scale=y.max()
    t,y,s=t[order]-origin,y[order]/scale,s[order]/scale
    lower=np.array([.05,-.1,-50,.2,.3,.3])
    upper=np.array([10,.1,t.max(),100,60,200])
    initial=np.clip([1,0,t[y.argmax()]-10,10,5,25],lower+1e-8,upper-1e-8)
    result=least_squares(lambda x:(mean(t,*x)-y)/s,initial,bounds=(lower,upper),
          method="trf",loss="linear",ftol=1e-6,xtol=1e-6,gtol=1e-6,max_nfev=150)
    if not result.success:return Curve("nonconvergence")
    a,b,t0,gamma,rise,fall=result.x
    grid=np.unique(np.r_[np.arange(0,t.max(),.1),t.max()])
    m=mean(grid,*result.x)
    if a+b*gamma<=0 or not np.isfinite(m).all() or m.min()<=0:return Curve("nonphysical")
    j=int(m.argmax())
    return Curve("ok",origin,t.max(),(a*scale,b*scale,t0,gamma,rise,fall),origin+grid[j],
                 float(scale*m[j]),float(2*result.cost/(len(t)-6)))

def combine(g,r,stable=False):
    row={f"{band}_{key}":v for band,c in [("g",g),("r",r)] for key,v in c.features(stable).items()}
    for offset in (0,10,30):
        t=r.peak+offset
        x,y=g.value(t),r.value(t)
        row["g_minus_r_"+str(offset)]=-2.5*np.log10(x/y) if x>0 and y>0 else np.nan
    return row
