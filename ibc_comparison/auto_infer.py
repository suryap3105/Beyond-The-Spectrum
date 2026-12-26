"""One automatic batch API for raw observations and a label-free offline replay."""
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from auto_policy import stages,decisions,targets,robust,TAGS,panels,finish,favour_plateau
from candidate import Candidate,combine,probs,route,CL,validate
from precision_inference import (make_features,predict_cached,checkpoint,confirm_scores,
                                 cost_ratio,blocks,vector)
from precision_refine import compute
from precision_policy import rules
from early_predict import make_aux,apply
from extend_replay import builder
from extend_features import one,prepare,EMPTY
from extend_automatic import automatic_input
from specialists import boundary

def original(candidate,visits,info,frames):
    ok=info.z.between(.0001,.5).values
    known={}
    blind={90:[]}
    early=None
    if ok.any():
        m=candidate.get('early_flat')
        mat=m.design(visits,info)
        early=np.mean([probs(h,mat) for h in m.flats],axis=0)
    risks=[]
    for day,frame in zip([30,60,90],frames):
        known[day]=[]
        for group in ['ZTF','original']:
            if not ok.any() and day!=90:continue
            pair=candidate.get(f'{group}_{day}')
            if day==90:blind[90].append(pair[0].predict(frame)['blend'])
            if ok.any():known[day].append(route(pair,frame)['blend'])
        risks.append(boundary(candidate.get('boundary_'+str(day)),frame,True))
    p=pd.DataFrame(combine('ZTF',ok,blind,known,early),index=info.index,columns=CL)
    return p,np.mean(blind[90],axis=0),np.mean(risks,axis=0)

def sparse(x,t,sed,refined,prior):
    # Reuse the same refined physical fits as the other experts.
    votes=[cost_ratio(checkpoint('screen')[0].predict(blocks(x,t,sed)),prior)]
    for name in ['joint','full','small']:
        design=vector(x,t,sed,pd.DataFrame(index=x.index),'fixed',name)
        m=checkpoint('fixed_'+name+'_more')
        votes.append(cost_ratio(m.predict(design,prior)['blend'],prior))
    polished=x.copy()
    polished[refined.columns]=refined
    h=checkpoint('late')[0]
    votes.append(cost_ratio(h.predict(blocks(polished,t,sed)),prior))
    return np.median(votes,axis=0)

def run(visits,info,host,limits,prior_flux,extra,frames,sed,refined,tables,compare=False):
    idx=info.index
    z=info.z.fillna(info.catalog)
    inputs=info.assign(z=z)
    # Retain the original redshift availability in the first-stage physical model.
    raw=[]
    for frame in frames:
        v=frame.copy()
        v.loc[info.z.isna(),v.columns.str.startswith('known_')]=np.nan
        raw.append(v)
    base,blind,risk=original(Candidate('ZTF'),visits,info,raw)
    x=frames[-1]
    t=frames[:2]
    scores=predict_cached(x,t,sed,base)
    calls=pd.concat(scores,axis=1)
    n=np.array([len(visits[k]) for k in idx])
    prior=checkpoint('screen')[0].prior
    old=rules(base.values,calls.screen[CL].values,calls.fixed[CL].values,prior,risk,n)['pool_mild_sparse_old']
    support=np.zeros(len(idx))
    low=idx[n<14]
    if len(low):
        support[n<14]=sparse(x.loc[low],[f.loc[low] for f in t],sed.loc[low],refined.loc[low],prior)
    score=confirm_scores(old,support,blind,calls.free[CL].values,calls.fixed[CL].values,prior,n)
    aux,shock=make_aux(idx,inputs,visits,limits,prior_flux,refit=refined)
    coverage=10*np.sqrt(calls.screen.ratio.values*calls.fixed.ratio.values)
    # The legacy API is called with no admissions. Only automatic diagnostics are retained.
    early=apply(x,t,sed,aux,host,shock,score,coverage,calls.free.ratio.values,np.zeros(len(idx),bool))
    r=stages(early,calls)
    s=builder(tables,TAGS)
    need=targets(r,s,tables)
    if compare:
        old=automatic_input(early)
        before=panels(old,s,tables)
        need |= old.panel_queue&before.queue_wide
    if need.any():
        v=robust(visits,inputs,extra,list(idx[need]))
    else:
        v=pd.DataFrame(index=idx,columns=['no_ia_II','fixed_II'],dtype=float)
    out=decisions(r,s,tables,v,x,z)
    if compare:
        out['previous']=finish(before,old,v,tables,favour_plateau(x,z)).queue_final
    return out

def metadata(visits,info):
    if not len(visits) or not info.index.is_unique or set(visits)!=set(info.index):
        raise ValueError('Require one metadata record per event')
    m=info.reindex(index=list(visits),columns=['ext0','ext1','z','catalog']).astype(float)
    if not np.isfinite(m[['ext0','ext1']]).all().all():raise ValueError('Missing extinction')
    for k in ['z','catalog']:
        if not m[k].dropna().between(.0001,.5).all():raise ValueError('Invalid redshift')
    return m

class Day90:
    """Supply photometry only. No input queue, labels, year or batch-size assumptions."""
    def predict(self,visits,info,limits=None,previous_flux=None,host=None,extended_flux=None,compare=False):
        with threadpool_limits(limits=1):
            m=metadata(visits,info)
            c={k:validate(v,90) for k,v in visits.items()}
            z=m.z.fillna(m.catalog)
            if host is None:host=pd.DataFrame(index=m.index)
            if not host.index.is_unique:raise ValueError('Duplicate host inputs')
            host=host.reindex(m.index)
            previous_flux=previous_flux or {}
            if extended_flux is None:extended_flux=previous_flux
            x,t,sed=make_features(c,m.assign(z=z))
            refined=[]
            tables={k:[] for k in ['fixed','free','plain']}
            for k,a in c.items():
                ext=m.loc[k,['ext0','ext1']].to_numpy(float)
                refined.append(compute(a,ext,z[k]))
                f=prepare(a,np.asarray(extended_flux.get(k,EMPTY),float))
                for arm in tables:
                    known=arm!='free' and pd.notna(z[k])
                    pref='known_' if known else 'free_'
                    params={n[len(pref):]:w for n,w in x.loc[k].items() if n.startswith(pref)}
                    tables[arm].append(one(a,ext,z[k] if known else np.nan,EMPTY if arm=='plain' else f,params))
            tables={k:pd.DataFrame(v,index=m.index) for k,v in tables.items()}
            return run(c,m,host,limits or {},previous_flux,extended_flux,t+[x],sed,
                       pd.DataFrame(refined,index=m.index),tables,compare)

