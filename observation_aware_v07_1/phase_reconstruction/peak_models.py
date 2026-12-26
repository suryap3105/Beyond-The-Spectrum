"""Model-specific conditional peak sets. Never use classification labels as fit inputs."""
import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import least_squares
from .baseline import fit_baseline
from evidence.common import *

def estimate(t,y,e,method):
    if len(t)<8 or np.max(y/e)<5:
        return None
    hi=np.flatnonzero(y/e>=3)
    if len(hi)<3: return None
    i=hi[np.argmax(y[hi])]
    if i<2 or i>len(t)-3:
        return None
    local=np.abs(t-t[i])<=18
    if method=='quadratic':
        if local.sum()<5 or min((local&(t<t[i])).sum(),(local&(t>t[i])).sum())<2:
            return None
        a,b,c=np.polyfit(t[local],y[local],2,w=1/e[local])
        if a>=0:return None
        peak=-b/(2*a)
        if abs(peak-t[i])>18:return None
        pred=np.polyval([a,b,c],t)
        df=local.sum()-3
    elif method=='spline':
        knots=[v for v in config('phase_config')['knots'] if t[2]<v<t[-3]]
        if len(t)<=len(knots)+4:return None
        try:
            fn=LSQUnivariateSpline(t,y,knots,w=1/e)
        except ValueError:
            return None
        grid=np.linspace(t[0],t[-1],801)
        peak=grid[np.argmax(fn(grid))]
        pred=fn(t)
        local=np.ones(len(t),bool);df=len(t)-4-len(knots)
    elif method=='asymmetric':
        def shape(v):
            a,p,l,r=v
            return a*np.exp(-.5*((t-p)/np.where(t<p,l,r))**2)
        opt=least_squares(lambda v:(shape(v)-y)/e,[y[i],t[i],12,24],
                          bounds=([0,t.min(),2,2],[np.inf,t.max(),60,100]),max_nfev=120)
        if not opt.success:return None
        peak=opt.x[1];pred=shape(opt.x)
        local=np.ones(len(t),bool);df=len(t)-4
    else:
        raise ValueError(method)
    if not t[1]<peak<t[-2] or not min(sum(t[hi]<peak),sum(t[hi]>peak)):
        return None
    return float(peak),float(np.sum(((y[local]-pred[local])/e[local])**2)/df),float(t[local].min()),float(t[local].max())

def models(out,daily):
    cfg=config('phase_config')
    rng=np.random.default_rng(cfg['seed'])
    baselines=[];fits=[];draws=[]
    for name in sorted({r['parent_id'] for r in daily}):
        for band in ['c','o']:
            origin=min(float(r['mjd']) for r in rows(V/'photometry/tns.csv') if parent(r['object'])==name and r['mag'])
            a=np.array([(r['mjd']-origin,r['flux'],r['error']) for r in daily if r['parent_id']==name and r['band']==band])
            u,v,s=a.T
            base=np.logical_or.reduce([(u>=l)&(u<h) for l,h in cfg['baseline']])
            active=(u>=cfg['interval'][0])&(u<=cfg['interval'][1])
            t,y,e=a[active].T
            for degree,b in enumerate(cfg['baselines']):
                result=fit_baseline(u[base],v[base],s[base],degree)
                key=dict(parent_id=name,band=band,baseline_model=b)
                baselines.append(dict(**key,n=int(base.sum()),coefficients=encode(result[0].tolist()) if result else None,
                    extra_noise=result[2] if result else None,AIC=result[3] if result else None))
                for m in cfg['models']:
                    row=dict(**key,model_name=m,source='ATLAS_FORCED',algorithm=cfg['version'],n=len(t),
                        fit_range=None,peak_mjd_estimate=None,peak_uncertainty=None,reduced_chi2=None,
                        accepted_draws=0,lo=None,median=None,hi=None,status='INSUFFICIENT_DATA',
                        failure_reason='sparse data, weak support or boundary maximum')
                    fits.append(row)
                    if result is None:continue
                    coef,cov,extra,_=result
                    X=np.vander(t/500,degree+1,increasing=True)
                    sigma=np.hypot(e,extra)
                    point=estimate(t,y-X@coef,sigma,m)
                    if point is None:continue
                    row.update(peak_mjd_estimate=round(origin+point[0],5),reduced_chi2=round(point[1],4),
                               fit_range=encode([round(origin+x,5) for x in point[2:]]))
                    support=[]
                    for j in range(cfg['draws']):
                        # Alternate conditional and shared-offset stress scenarios. No population weights.
                        correlated=j%2
                        signal=y-X@rng.multivariate_normal(coef,cov)+rng.normal(size=len(y))*sigma
                        if correlated:
                            signal+=rng.normal()*np.median(e)+rng.normal()*.03*y
                        z=estimate(t,signal,sigma,m)
                        if z is None:continue
                        peak=round(origin+z[0],5)
                        support.append(peak)
                        draws.append(dict(**key,model=m,trial=j,shared_stress=correlated,peak=peak))
                    row['accepted_draws']=len(support)
                    if len(support)<cfg['draws']*.6:
                        row['failure_reason']='less than 60 percent supported perturbations'
                        continue
                    lo,mid,hi=np.round(np.percentile(support,[5,50,95]),5)
                    row.update(lo=lo,median=mid,hi=hi,peak_uncertainty='conditional p05 to p95',status='EXPLORATORY',failure_reason='')
    for filename,records in [('baselines',baselines),('fits',fits),('peak_draws',draws)]:
        table(out/'phase'/(filename+'.csv'),records)
    return fits
