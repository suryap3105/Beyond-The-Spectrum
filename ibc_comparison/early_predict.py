"""Research inference using pre-trigger upper limits, signed flux, host photometry and IIb experts."""
from functools import lru_cache
import joblib
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from early_fetch import ROOT
from early_physics import observe
from early_policy import decide,QUEUE_ONLY,check_views
from early_reject import features as competing_features
from early_specialist import design
from early_train import assemble
from precision_inference import PrecisionCandidate,make_features,predict_cached,checkpoint,paired_input
from precision_metrics import cost_ratio
from pivot_model import validate
from physics import fit_lightcurve

@lru_cache(8)
def load(name):
    return joblib.load(ROOT/(name+'.joblib'))

def check_aux(a,limit=False):
    v=np.asarray(a,float)
    if not v.size:return np.empty((0,4))
    if v.ndim!=2 or v.shape[1]!=4 or not np.isfinite(v).all() or not np.isin(v[:,1],[0,1]).all() or np.any(v[:,3]<=0):
        raise ValueError('Invalid auxiliary photometry')
    if limit:
        if np.any(v[:,0]>=0) or np.any(v[:,0]<-60) or np.any(v[:,2]<=0) or not np.allclose(v[:,2],5*v[:,3]):
            raise ValueError('Use positive 5-sigma bounds before discovery')
    elif np.any((v[:,0]<-40)|(v[:,0]>21)):
        raise ValueError('Signed observations outside the audit window')
    return v

def make_aux(keys,info,visits,limits,forced,refit=None):
    metrics={k:[] for k in ['free','fixed']}
    gains=[]
    for k in keys:
        v=validate(visits[k],90)
        u=check_aux(limits.get(k,[]),True)
        f=check_aux(forced.get(k,[]))
        if len(f):
            duplicate=(abs(f[:,0,None]-(v[:,0]-v[0,0]))<=2/86400)&(f[:,1,None]==v[:,1])
            f=f[~duplicate.any(axis=1)]
        r=info.loc[k]
        ext=np.array([r.ext0,r.ext1])
        params=None
        for mode in ['free','fixed']:
            z=np.nan if mode=='free' else r.z
            if params is None or .0001<=z<=.5:
                if refit is None:
                    params=fit_lightcurve(v,'ZTF',ext,z,refine=True)
                else:
                    key='known_' if .0001<=z<=.5 else 'free_'
                    params={c[len(key):]:x for c,x in refit.loc[k].items() if c.startswith(key)}
            metrics[mode].append(observe(v,f,u,params,ext))
        gains.append(params['cool_gain'])
    return {k:pd.DataFrame(m,index=keys) for k,m in metrics.items()},np.array(gains)

def apply(x,t,sed,aux,host,shock,score,coverage,free,queue):
    hcols=['r','gr','offset','radius']
    host=host.reindex(index=x.index,columns=host.columns.union(hcols,sort=False))
    risks=[]
    ratios=[]
    for mode in ['fixed','free']:
        m=load(mode+'_both')
        xx=assemble(x,t,sed,aux[mode],host,mode)['both']
        ratios.append(cost_ratio(m.predict(xx),m.prior))
        risks.append(load(mode+'_transfer').predict(design(x,mode=='fixed')))
    model,cuts=load('competing')
    matrix=competing_features(x,sed,host,aux['fixed'])
    competing=model.predict(matrix)
    result=decide(score,coverage,free,queue,ratios,risks,load('fixed_transfer').prior,shock,aux['fixed'],competing,cuts)
    views=[(competing,cuts)]
    for block in ['shape','limits','host']:
        expert,limit=load('competing_'+block)
        views.append((expert.predict(matrix),limit))
    return check_views(pd.DataFrame(result,index=x.index),views)

class EarlyCandidate:
    """Time relative to trigger for auxiliary tables only. One metadata row per current parent."""
    def __init__(self):
        self.previous=PrecisionCandidate()

    def predict(self,visits,info,limits=None,forced=None,host=None,queue=None):
        with threadpool_limits(limits=1):
            old=self.previous.predict(visits,info,queue)
            keys=old.index
            info=info.loc[keys].copy()
            if 'z' not in info:info['z']=np.nan
            if 'catalog' in info:info['z']=info.z.fillna(info.catalog)
            info['z']=pd.to_numeric(info.z,errors='coerce')
            x,t,sed=make_features(visits,info)
            support=predict_cached(x,t,sed)
            coverage=10*np.sqrt(support['screen'].ratio.values*support['fixed'].ratio.values)
            aux,gain=make_aux(keys,info,visits,limits or {},forced or {})
            if host is None:host=pd.DataFrame(index=keys)
            if not host.index.is_unique:raise ValueError('Nonunique host input')
            flags=np.zeros(len(x),bool) if queue is None else queue.loc[keys].to_numpy(bool)
            result=apply(x,t,sed,aux,host,gain,old.ibc_score.values,coverage,support['free'].ratio.values,flags)
            if queue is None:
                result=result.drop(columns=QUEUE_ONLY)
            return result

