"""Explicit losses and retention tests for the new classifier on historical ZTF."""
import numpy as np
import pandas as pd
from precision_metrics import DEST,CACHE,baseline,decision,cohort,cost_ratio
from precision_trade import prob,read

def rules(old,screen,matched,prior,risk,visits=None):
    """Inputs are three-class estimates, training prevalence, and optional prior IIb risk."""
    c=lambda a:cost_ratio(a,prior)
    p=(old+screen)/2
    q=(old+screen+matched)/3
    scores=dict(original=c(old),screen=c(screen),pool=c(p),panel=c(q))
    # Recover objects with strong evidence on multiple classifiers.
    scores['median']=np.median([c(old),c(screen),c(matched)],axis=0)
    for name,v in [('pool',p),('panel',q),('screen',screen)]:
        # Charge for both types of wrong decisions. Normalize by the cost for the strongest alternative.
        odds=v/np.sqrt(prior)
        scores[name+'_sum']=odds[:,2]/np.maximum(odds[:,0]+odds[:,1],1.e-10)
        if risk is not None:
            for scale,tag in [(0.5,'mild'),(1.,'full')]:
                r=v.copy()
                amount=r[:,2]*risk*scale
                r[:,1]+=amount
                r[:,2]-=amount
                scores[name+'_'+tag]=c(r)
    if risk is not None and visits is not None:
        low=np.asarray(visits)<14
        for tag in ['pool_mild','pool_full']:
            # Preserve the old decision on poorly sampled events, or admit either positive.
            scores[tag+'_sparse_old']=np.where(low,scores['original'],scores[tag])
            scores[tag+'_sparse_union']=np.where(low,np.maximum(scores['original'],scores[tag]),scores[tag])
    return scores

def vetoes(screen,matched,prior,cuts):
    a,b=cost_ratio(screen,prior),cost_ratio(matched,prior)
    return dict(training_floor=a>=cuts['floor'],conflict10=(b>=.1),
                both10=(a>=.1)|(b>=.1),both3=(a>=1/3)|(b>=1/3),
                floor_and_conflict=(a>=cuts['floor'])&(b>=.1),
                consensus=(a*b>=.1**2))

def analyze():
    d=baseline()
    tr=cohort().query("status=='train'")
    order=['Ia','II','Ibc']
    prior=tr.family.value_counts(normalize=True).reindex(order).values
    oof=pd.read_csv(DEST/'screen_oof.csv',index_col='parent',float_precision='round_trip').loc[tr.index]
    floor=cost_ratio(oof[order].values,prior)[tr.y.eq(1)].min()
    saved=read('screen',d)
    configs,post,accept=[],[],[]
    calls={}
    reference=d.old_cut
    diagnostic=d[['oid','label','n','year','has_z','final','old_cut','preserve','old_cost']].copy()
    for panel in ['base','original_input','thin']:
        f=DEST/f'calls_{panel}.parquet'
        if f.exists():
            m=pd.read_parquet(f).loc[d.index]
            old,q,b=[m[k][order].values for k in ['original','screen','fixed']]
        elif panel=='base':
            old,q,b=prob(d,'final'),saved[order].values,prob(read('pair_all',d),'fixed')
        else:
            continue
        data=pd.read_csv(CACHE/'thin_ZTF.csv',index_col='parent',float_precision='round_trip').loc[d.index] if panel=='thin' else d
        risk=data[['routed_boundary_'+str(day) for day in [30,60,90]]].mean(axis=1).values
        assert np.isfinite(risk).all() and (risk>=0).all() and (risk<=1).all()
        scores=rules(old,q,b,prior,risk,data.n_seen)
        flags=vetoes(q,b,prior,dict(floor=floor))
        if panel=='base':
            assert np.array_equal(scores['original']>1,d.old_cost)
        for name,score in scores.items():
            keep=score>1
            if panel=='base':
                calls[name]=keep
                diagnostic[name]=score
                for limit in [20,27,36,49]:
                    cut=np.sort(score[d.y==0])[::-1][limit]
                    post.append(dict(rule=name,limit=limit,**decision(d,score>cut)))
                cut=np.sort(score[d.y==1])[::-1][64]
                post.append(dict(rule=name,limit='any65',**decision(d,score>=cut)))
            configs.append(dict(panel=panel,rule=name,**decision(d,keep),
                                gained=int((keep&~d.old_cost)@d.y),displaced=int((~keep&d.old_cost)@d.y)))
        for name,flag in flags.items():
            # Only this comparison is conditional on the already selected 128 candidates.
            if panel=='base':
                diagnostic[name]=flag
                accept.append(dict(filter=name,**decision(d,reference&flag)))
    k=d.final>np.sort(d.loc[d.y==0,'final'])[::-1][36]
    diagnostic['reference_at_36']=k
    assert decision(d,k)['fp']==36
    diagnostic.loc[k&d.y.eq(0)].sort_values('final',ascending=False).to_csv(DEST/'cohort_36.csv')
    diagnostic.to_csv(DEST/'decisions_by_parent.csv')
    a=pd.DataFrame(configs)
    a.to_csv(DEST/'rules.csv',index=False)
    print(a.query("panel=='base'").round(4).to_string(index=False),flush=True)
    print(a.query("panel!='base' and rule in ['original','pool','pool_mild','pool_full','pool_sum']").round(4).to_string(index=False))
    e=pd.DataFrame(accept)
    e.to_csv(DEST/'filters.csv',index=False)
    print(e.round(4).to_string(index=False))
    pd.DataFrame(post).to_csv(DEST/'rules_cap.csv',index=False)
    print('Original score at 36 FP',decision(d,k))
    print(pd.crosstab(d.loc[k&d.y.eq(0)].label,d.loc[k&d.y.eq(0)].n.lt(14)))
    # Conditional paired bootstrap for changes in decision counts at the frozen cost rule.
    keys=list(calls)
    changes=(np.array(list(calls.values()),int)-d.old_cost.to_numpy(int))
    rng=np.random.default_rng(8123)
    z=np.zeros((4000,len(keys),2),dtype=int)
    for y in [0,1]:
        for yr in d.year.unique():
            cols=(d.year==yr)&(d.y==y)
            cnt=cols.sum()
            dif=changes[:,cols]
            # Compress identical event contributions before resampling.
            vals,n=np.unique(dif.T,axis=0,return_counts=True)
            z[:,:,y]+=rng.multinomial(cnt,n/cnt,4000)@vals
    lo,hi=np.quantile(z,[.025,.975],axis=0)
    ci=pd.DataFrame(dict(rule=keys,tp_low=lo[:,1],tp_high=hi[:,1],fp_low=lo[:,0],fp_high=hi[:,0]))
    print(ci.round(2).to_string(index=False))
    ci.to_csv(DEST/'rules_intervals.csv',index=False)
if __name__=='__main__':
    analyze()

