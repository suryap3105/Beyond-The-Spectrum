"""Post-audit diagnostic. No effect on the frozen decision, model list or accepted trials."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from common import *

def kernel(t,u,length):
    d=np.sqrt(3)*abs(t[:,None]-u[None,:])/length
    return (1+d)*np.exp(-d)

def choose(t,y,C):
    # Grid fixed for all three targets. Each inner fit uses only its training rows.
    best=None
    for scale in (4.,7.,11.,16.,23.,32.):
        corr=kernel(t,t,scale)
        for amp in (25.,50.,100.,200.,400.):
            cf=cho_factor(amp**2*corr+C,lower=True)
            w=cho_solve(cf,y)
            cost=float(y@w+2*np.log(np.diag(cf[0])).sum())
            if best is None or cost<best[0]:best=(cost,scale,amp,cf,w)
    return best

def audit(n,b,time,y,C):
    if len(y)<8 or sum(y/np.sqrt(np.diag(C))>=3)<3:return [],None
    held=[]
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        _,scale,amp,cf,w=choose(time[keep],y[keep],C[np.ix_(keep,keep)])
        k=amp**2*kernel(time[i:i+1],time[keep],scale)[0]+C[i,keep]
        pred=float(k@w)
        sigma=float(np.sqrt(amp**2+C[i,i]-k@cho_solve(cf,k)))
        held.append(dict(name=n,band=b,midpoint=time[i],observed=y[i],expected=pred,predictive_sigma=sigma,
                         residual_z=(y[i]-pred)/sigma,training_days=len(w),length=scale,amplitude=amp))
    _,scale,amp,cf,w=choose(time,y,C)
    grid=np.arange(np.ceil(time.min()*2)/2,time.max(),.5)
    k=amp**2*kernel(grid,time,scale)
    mean=k@w
    cond=amp**2*kernel(grid,grid,scale)-k@cho_solve(cf,k.T)
    L=np.linalg.cholesky((cond+cond.T)*.5+np.eye(len(grid))*1e-8)
    curves=mean[:,None]+L@np.random.default_rng(72311).normal(size=(len(grid),512))
    peak=grid[np.argmax(curves,axis=0)]
    edge=np.mean((peak<=time[1])|(peak>=time[-2]))
    lo,med,hi=np.percentile(peak,[5,50,95])
    return held,dict(name=n,band=b,days=len(time),scale=scale,amplitude=amp,
        predictive_rms=float(np.mean([r['residual_z']**2 for r in held])**.5),
        largest_abs_z=max(abs(r['residual_z']) for r in held),boundary_fraction=float(edge),
        p05=lo,p50=med,p95=hi,status='POST_HOC_DIAGNOSTIC',approved=False)
