"""90-day ZTF research inference using only locally generated checkpoints."""
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from precision_model import DEST, CL, vector, paired_input
from precision_metrics import cost_ratio
from precision_templates import one
from pivot_model import validate,features

@lru_cache(4)
def checkpoint(tag):
    return joblib.load(DEST/(tag+'.joblib'))

def blocks(x,t,sed):
    empty=pd.DataFrame(index=x.index)
    return pd.concat([vector(x,t,sed,empty,'fixed','joint'),
                    vector(x,t,sed,empty,'free','small').add_prefix('observer_')],axis=1)

def make_features(visits,info):
    if not visits or set(visits)!=set(info.index) or not info.index.is_unique:
        raise ValueError('Each parent needs one metadata row')
    batch={day:[] for day in (30,60,90)}
    sed=[]
    for k in visits:
        row=info.loc[k]
        ext=[row.ext0,row.ext1]
        z=row.get('z',np.nan)
        if pd.isna(z):
            z=np.nan
        if not np.isnan(z) and not .0001<=z<=.5:
            raise ValueError('Supply a valid redshift or leave it missing')
        for day in batch:
            a=validate(visits[k],day)
            batch[day].append(features(a,'ZTF',ext,z,27.5))
        sed.append(one(a,ext,z))
    def frame(rows):
        return pd.DataFrame(rows,index=list(visits))
    return frame(batch[90]),[frame(batch[h]) for h in [30,60]],frame(sed)

def predict_cached(x,t,sed,previous=None):
    """previous is the optional original 3-column Candidate output, aligned by index."""
    head,cuts=checkpoint('screen')
    matched=checkpoint('pair_all')
    prior=head.prior
    np.testing.assert_allclose(matched[0].prior,prior)
    p=head.predict(blocks(x,t,sed))
    a,b=[m.predict(paired_input(x,i==1))['blend'] for i,m in enumerate(matched)]
    ok=x.get('known_salt_z',pd.Series(np.nan,index=x.index)).notna().values
    b[~ok]=a[~ok]
    models=dict(free=a,fixed=b,screen=p)
    if previous is not None:
        if set(previous.index)!=set(x.index) or not previous.index.is_unique:
            raise ValueError('Previous scores must match the input parents')
        old=previous.loc[x.index,CL].values
        models.update(original=old,mean_screen=(p+old)/2,mean_fixed=(b+old)/2,panel=(p+b+old)/3)
    out={}
    for k,m in models.items():
        if np.any(m<0) or not np.allclose(m.sum(1),1.):
            raise ArithmeticError('Invalid class probabilities')
        ratio=cost_ratio(m,prior)
        f=pd.DataFrame(m,index=x.index,columns=CL)
        f['ratio']=ratio
        f['cost']=ratio>1
        if k=='screen':
            f['pass_veto']=ratio>=cuts['floor']
            f['recall60']=ratio>=cuts['recall60']
            f['low_fp']=ratio>cuts['low_fp']
            f['mid_fp']=ratio>cuts['mid_fp']
        out[k]=f
    return out

def predict(visits,info,previous=None):
    """ZTF g/r detections at zero point 27.5. Use only information available by the cutoff."""
    with threadpool_limits(limits=1):
        return predict_cached(*make_features(visits,info),previous=previous)


def confirm_scores(current,support,blind,free,fixed,prior,n):
    """Add sparse corroboration and require two lower bounds on independent view support."""
    low=np.asarray(n)<14
    first=np.where(low,np.maximum(current,support),current)
    check=cost_ratio(free,prior)
    joint=np.cbrt(check*cost_ratio(fixed,prior)*cost_ratio(blind,prior))
    return np.minimum.reduce([first,5*check,3*joint])

def sparse_support(x,t,sed,visits,info,prior):
    from precision_refine import compute
    votes=[cost_ratio(checkpoint('screen')[0].predict(blocks(x,t,sed)),prior)]
    for name in ['joint','full','small']:
        design=vector(x,t,sed,pd.DataFrame(index=x.index),'fixed',name)
        m=checkpoint('fixed_'+name+'_more')
        votes.append(cost_ratio(m.predict(design,prior)['blend'],prior))
    rows=[]
    for k in x.index:
        e=info.loc[k]
        rows.append(compute(validate(visits[k],90),[e.ext0,e.ext1],e.z))
    polished=x.copy()
    update=pd.DataFrame(rows,index=x.index)
    polished[update.columns]=update
    h=checkpoint('late')[0]
    votes.append(cost_ratio(h.predict(blocks(polished,t,sed)),prior))
    return np.median(votes,axis=0)

class PrecisionCandidate:
    """Research-only assisted calls and optional veto of an independent input queue."""
    def __init__(self):
        from candidate import Candidate
        self.old=Candidate('ZTF')

    def predict(self,visits,info,queue=None,confirm=True):
        """Use z for the original channel. Optional supplementary redshift goes in catalog."""
        from specialists import boundary
        from precision_policy import rules,vetoes
        with threadpool_limits(limits=1):
            info=info.copy()
            if 'z' not in info:
                info['z']=np.nan
            if 'catalog' not in info:
                info['catalog']=np.nan
            original=self.old.predict(visits,info[['z','ext0','ext1']])
            z=info.z.fillna(info.catalog)
            x,t,sed=make_features(visits,info.assign(z=z))
            out=predict_cached(x,t,sed)
            risks=[]
            for day,f in zip([30,60,90],[*t,x]):
                frame=f.copy()
                frame.loc[info.loc[x.index].z.isna(),frame.columns.str.startswith('known_')]=np.nan
                risks.append(boundary(self.old.get('boundary_'+str(day)),frame,True))
            risk=np.mean(risks,axis=0)
            head,cuts=checkpoint('screen')
            n=[len(validate(visits[k],90)) for k in x.index]
            args=(out['screen'][CL].values,out['fixed'][CL].values,head.prior)
            scores=rules(original.values,*args,risk,n)
            result=pd.DataFrame(scores,index=x.index)
            result['n_seen']=n
            result['risk_IIb']=risk
            result['ibc_score']=result.pool_mild_sparse_old
            if confirm:
                blind=self.old.predict(visits,info[['ext0','ext1']],no_z=True)
                low=x.index[np.array(n)<14]
                support=pd.Series(0.,index=x.index)
                if len(low):
                    support.loc[low]=sparse_support(x.loc[low],[v.loc[low] for v in t],sed.loc[low],visits,
                                                   info.assign(z=z),head.prior)
                result['ibc_score']=confirm_scores(result.ibc_score,support,blind.values,out['free'][CL].values,
                                                   out['fixed'][CL].values,head.prior,n)
            result['ibc_call']=result.ibc_score>1.
            filters=vetoes(*args,cuts)
            result['pass_consensus']=filters['consensus']
            if queue is not None:
                if not isinstance(queue,pd.Series) or not queue.index.is_unique or set(queue.index)!=set(x.index) or queue.isna().any() or not pd.api.types.is_bool_dtype(queue):
                    raise ValueError('Supply a boolean queue indexed by the same parents')
                result['retained']=queue.loc[x.index]&result.pass_consensus
                if confirm:
                    result['expanded_queue']=result.retained|(result.ibc_call&(out['free'].ratio>2))
            return result

