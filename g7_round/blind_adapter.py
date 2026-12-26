"""Pure label-free transformations. No cohort loader, no outcome or G7 access."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import logit
from hashlib import sha256

def episode(visits):
    v=np.asarray(visits,dtype=float)
    if v.size==0:return np.empty((0,4))
    if v.ndim!=2 or v.shape[1]!=4:raise ValueError('unknown detection schema')
    if not np.isin(v[:,1],[0,1]).all():raise ValueError('unknown band')
    take=np.isfinite(v).all(axis=1)&(v[:,3]>0)&(v[:,2]>=5*v[:,3])
    a=v[take]
    a=a[np.argsort(a[:,0],kind='stable')]
    return a[(a[:,0]-a[0,0])<=90] if len(a) else a

def status(a,ext,zp,fit_function,cols):
    ext=np.asarray(ext,dtype=float)
    if ext.shape!=(2,) or not np.isfinite(ext).all() or not np.isfinite(zp):
        raise ValueError('unresolved units or foreground')
    if not len(a):return 'empty',np.nan,None
    flux=a[:,2]*10**(.4*(23.90006562228-zp+ext[a[:,1].astype(int)]))
    peak=23.9000656-2.5*np.log10(flux.max())
    if len(a)<4 or np.ptp(a[:,0])<1:return 'insufficient',peak,None
    try:
        f=fit_function(a,'ZTF',ext,z=None,zp=zp,refine=False)
    except (ValueError,ZeroDivisionError,OverflowError,RuntimeError,FloatingPointError):
        return 'failed',peak,None
    if not all(np.isfinite(f[k+'_loss']) for k in ('salt','arn','plateau','cool')):return 'failed',peak,None
    if len(cols)!=94 or not set(cols)<=set(f):raise ValueError('incompatible physical feature definitions')
    v=pd.Series([f[c] for c in cols],index=cols,dtype=float).replace([np.inf,-np.inf],np.nan)
    return 'fit',peak,v

def gate(physical,baseline_p,sparse_p,cuts):
    b=logit(np.clip(baseline_p,1e-6,1-1e-6))+np.log(2.)
    s=logit(np.clip(sparse_p,1e-6,1-1e-6))+np.log(4.)
    temporal=.25*b+.75*s
    if not np.isfinite(temporal).all():raise ValueError('invalid temporal admission')
    return gate_margins(physical,temporal,cuts)

def gate_margins(physical,temporal,cuts):
    return (np.asarray(physical)>=cuts['physical_blind'])|(np.asarray(temporal)>=cuts['temporal'])

def host_inputs(frame,expected):
    keys=['redshift','sigma_z','peak_abs','peak_err','gr','luminosity','dlr']
    if not frame.index.is_unique:raise ValueError('ambiguous parent')
    x=frame.loc[:,keys].add_prefix('host_')
    if list(x)!=expected or np.isinf(x.to_numpy()).any():raise ValueError('host input contract failed')
    if not frame.timely.eq(True).all() or frame.ps1_overlap.ne(False).any():raise ValueError('time safety unresolved')
    if x.loc[~frame.associated].notna().any().any():raise ValueError('features for unassociated host')
    return x

def ranked_scores(x,host,admitted,supported,candidate,reference,predict):
    if not x.index.is_unique or not all(x.index.equals(frame.index) for frame in [host,admitted,supported]):
        raise ValueError('mismatched parents')
    if list(x)!=candidate['cols'] or list(x)!=reference['cols']:raise ValueError('feature mismatch')
    take=admitted.eq(True)&supported.eq(True)
    scores=pd.DataFrame(index=x.index,columns=['C2','P0prime'],dtype=float)
    if take.any():
        scores.loc[take,'C2']=predict(candidate,x[take],host_inputs(host,candidate['host_cols'])[take])
        scores.loc[take,'P0prime']=predict(reference,x[take],None)
    return scores

def budget(scores,admit):
    if not scores.index.is_unique or not scores.index.equals(admit.index):raise ValueError('invalid index')
    finite=scores.where(admit.eq(True)&np.isfinite(scores))
    return finite.rank(method='max',ascending=False).le(29)

def stage1_check(n,success,admitted):
    if not all(isinstance(x,(int,np.integer)) for x in (n,success,admitted)):raise ValueError('integer inventories required')
    if n!=956 or not (0<=success<=n and 0<=admitted<=n):raise ValueError('incomplete roster')
    a=1670*success-1540*n
    b=1670*admitted-1186*n
    return dict(fit_difference_pp=100*a/(1670*n),admission_difference_pp=100*b/(1670*n),
                rates_pass=bool(10*max(abs(a),abs(b))<=1670*n))
