"""Single controlled outcome join. No prediction or fitting code is invoked."""
from go_common import *
import numpy as np,pandas as pd
import pyarrow.parquet as pq
from go_lock import verify_lock,arms
import re
DRAWS=20000
SEED=1472026
cats=['other_Ia','Ibc','IIb','peculiar_Ia','other_II']
def rate(x,n,name):
    v=interval(int(x),int(n))
    return dict(zip([name,name+'_lo',name+'_hi'],v))
def summary(f,k,scope):
    b=f.family.eq('Ibc')
    m=f[k+'_selected']
    n=len(f); pos=int(b.sum()); reviews=int(m.sum()); hits=int((m&b).sum())
    e=[None]*3
    if reviews and pos:
        pr=interval(hits,reviews,.975);base=interval(pos,n,.975)
        e=[pr[0]/base[0],pr[1]/base[2],pr[2]/base[1]]
    return dict(scope=scope,arm=k,n=n,ibc=pos,controls=n-pos,scorable=int(f[k].notna().sum()),
        reviews=reviews,tp=hits,fp=reviews-hits,**rate(pos,n,'prevalence'),**rate(hits,reviews,'precision'),
        **rate(hits,pos,'recall'),enrichment=e[0],enrichment_lo=e[1],enrichment_hi=e[2])
def table(f):
    stats=[];contam=[];loss=[];types=[]
    scopes=[('pooled',f)]
    for key in ['peak_year','source']:
        for val,q in f.groupby(key,observed=True):scopes.append((key+'='+str(val),q))
    for tag,q in scopes:
        for arm in arms:
            r=summary(q,arm,tag)
            stats.append(r)
            chosen=q[arm+'_selected']
            mask=q.family.eq('Ibc')
            for cat in cats:
                pop=q.category.eq(cat)
                x=int((chosen&pop).sum())
                denom=r['fp'] if cat!='Ibc' else r['reviews']
                contam.append(dict(scope=tag,arm=arm,category=cat,eligible=int(pop.sum()),x=x,denominator=denom,
                    **rate(x,denom,'fraction'),**rate(x,int(pop.sum()),'selection_rate')))
            for typ,g in q.groupby('type',observed=True):
                x=int(g[arm+'_selected'].sum())
                types.append(dict(scope=tag,arm=arm,subtype=typ,n=len(g),x=x,**rate(x,len(g),'selected_rate')))
            reasons={'gate':~q.admit,'no_score':q.admit&q[arm].isna(),'below_capacity':q[arm].notna()&~chosen}
            assert sum(int((mask&m).sum()) for m in reasons.values())==r['ibc']-r['tp']
            for reason,m in reasons.items():
                x=int((mask&m).sum())
                loss.append(dict(scope=tag,arm=arm,reason=reason,x=x,n=r['ibc'],**rate(x,r['ibc'],'fraction')))
    return tuple(pd.DataFrame(t) for t in (stats,contam,loss,types))
def plan(scores):
    ordered=np.argsort(-scores,kind='stable')
    ix=ordered[np.isfinite(scores[ordered])]
    ends=np.flatnonzero(np.r_[scores[ix][:-1]!=scores[ix][1:],True]) if len(ix) else np.empty(0,dtype=int)
    return ix,ends
def queue(draw_counts,y,order,k=29):
    ix,ends=order
    if not len(ix):return np.zeros(len(draw_counts)),np.zeros(len(draw_counts))
    v=draw_counts[:,ix]
    size=np.cumsum(v,axis=1)[:,ends]
    successes=np.cumsum(v*y[ix],axis=1)[:,ends]
    ok=size<=k
    return np.where(ok,size,0).max(axis=1),np.where(ok,successes,0).max(axis=1)
def paired(f,stats):
    rng=np.random.default_rng(SEED)
    n=len(f)
    arr={k:plan(f[k].to_numpy(float)) for k in arms}
    y=f.family.eq('Ibc').to_numpy(int)
    samples={k:[] for k in arms}
    keys=['tp','fp','reviews','precision','recall','enrichment']
    for j in range(0,DRAWS,250):
        ii=rng.integers(0,n,size=(250,n))
        cnt=np.bincount((ii+np.arange(250)[:,None]*n).ravel(),minlength=n*250).reshape(250,n)
        pos=cnt@y
        for k in arms:
            count,tp=queue(cnt,y,arr[k])
            with np.errstate(divide='ignore',invalid='ignore'):
                samples[k].append(np.column_stack((tp,count-tp,count,tp/count,tp/pos,(tp/count)/(pos/n))))
    point=stats[stats.scope=='pooled'].set_index('arm')
    values={k:np.vstack(v) for k,v in samples.items()}
    pts={k:point.loc[k,keys].to_numpy(float) for k in arms}
    union=[]
    for ref in arms[1:]:
        name='C2-'+ref
        values[name]=values['C2']-values[ref]
        pts[name]=pts['C2']-pts[ref]
        u=f.C2_selected;v=f[ref+'_selected'];b=f.family.eq('Ibc')
        for a,m in [('both',u&v),('C2_only',u&~v),('comparator_only',v&~u),('neither',~u&~v)]:
            x=int((m&b).sum())
            union.append(dict(comparator=ref,membership=a,parents=int(m.sum()),ibc=x,n=int(b.sum()),**rate(x,b.sum(),'ibc_share')))
    intervals=[]
    for k,v in values.items():
        for i,metric in enumerate(keys):
            valid=v[np.isfinite(v[:,i]),i]
            limits=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
            intervals.append(dict(arm=k,metric=metric,n=n,point=pts[k][i],lo=limits[0],hi=limits[1],valid=len(valid),draws=DRAWS))
    return pd.DataFrame(intervals),pd.DataFrame(union),values
def selftest():
    rng=np.random.default_rng(992)
    for scores in [np.array([5.,4.,4.,1.,np.nan]),np.array([np.nan]*5),np.arange(5.)]:
        y=np.array([0,1,0,1,1]); c=rng.multinomial(5,[.2]*5,128)
        size,tp=queue(c,y,plan(scores),3)
        for i,r in enumerate(c):
            ix=np.repeat(np.arange(5),r)
            keep=pd.Series(scores[ix]).rank(method='max',ascending=False).le(3).to_numpy()
            assert size[i]==int(keep.sum()) and tp[i]==y[ix][keep].sum()
    for x,bound in [(9,2.866),(10,3.323),(13,4.789),(14,5.306)]:
        assert abs(interval(x,29,.975)[1]/interval(37,956,.975)[2]-bound)<.001
    f=pd.DataFrame({'family':['Ibc','Ia','II','Ibc','Ia'],'type':['SN Ib','SN Ia','SN IIb','SN Ic','SN Ia-pec'],
        'category':['Ibc','other_Ia','IIb','Ibc','peculiar_Ia'],'peak_year':[2024]*4+[2025],'source':['X']*5,
        'admit':[True,True,True,True,False]})
    for k in arms:
        f[k]=[1.,3.,2.,np.nan,np.nan]
        f[k+'_selected']=[True,True,True,False,False]
    st,*_=table(f)
    results,overlap,_=paired(f,st)
    assert len(results)==30 and len(overlap)==8
    print('Synthetic tied queues, empty scores, paired differences and threshold examples passed')
def analyze():
    commit_file('G7_ANALYSIS.md')
    commit_file('go_outcomes.py')
    ver=Q/'queue_verification.json'
    commit_file(ver)
    meta=read(ver)
    assert not meta['labels_joined'] and not B.exists()
    assert meta['queue_commit']==git('log','-1','--format=%H','--',str(W))
    assert meta['receipt']==sha(W/'receipt.json') and meta['ledger']==sha(W/'all.parquet')
    f=verify_lock()
    ids,receipt=manifest()
    assert list(f.index)==ids and f.index.name=='oid'
    assert meta['counts']=={k:int(f[k+'_selected'].sum()) for k in arms}
    pin(P/'E/common.py','0af7ecf27b06501177212f783c1cb5033beeaa4f9345786dcc5d09bf8081b40a')
    path=lock_path()
    B.mkdir()
    save(B/'start.json',dict(**stamp(),queue_verification=sha(ver),queue_commit=meta['queue_commit'],sealed_sha256=receipt['sealed_sha256']))
    data=pq.ParquetFile(path).read(columns=['oid','family','type'],use_threads=False,use_pandas_metadata=False).to_pandas(ignore_metadata=True)
    labels=data.drop_duplicates().set_index('oid',verify_integrity=True)
    assert sorted(labels.index)==ids and not labels.isna().any().any()
    assert labels.family.isin(['Ibc','Ia','II']).all()
    assert labels.type.isin(['SN Ib','SN Ic','SN Ic-BL','SN Ib/c']).equals(labels.family.eq('Ibc'))
    assert int(labels.family.eq('Ibc').sum())==receipt['Ibc']
    def category(t):
        if t in ['SN Ib','SN Ic','SN Ic-BL','SN Ib/c']:return 'Ibc'
        t=re.sub(r'^SN\s*','',str(t).strip())
        if t=='IIb':return 'IIb'
        if t.startswith('Ia'):return 'peculiar_Ia' if t!='Ia' and '91T' not in t else 'other_Ia'
        return 'other_II'
    labels['category']=labels.type.map(category)
    f=f.join(labels,how='left',validate='one_to_one')
    f.to_parquet(B/'joined.parquet')
    stats,contam,loss,types=table(f)
    ci,ov,samples=paired(f,stats)
    for name,tab in [('summary',stats),('contamination',contam),('misses',loss),('types',types),('paired',ci),('overlap',ov)]:
        tab.to_csv(B/(name+'.csv'),index=False,lineterminator='\n')
    np.savez_compressed(B/'bootstrap.npz',**samples)
    main=stats.loc[(stats.arm=='C2')&(stats.scope=='pooled')].iloc[0]
    lower=float(main.enrichment_lo) if main.reviews and main.ibc else None
    result='undefined' if lower is None else 'A' if lower>5 else 'B' if lower>3 else 'C'
    seal(B,queue_commit=meta['queue_commit'],joined_once=True,models_run=False,primary_lower=lower,
         interpretation=result,n=len(f),seed=SEED,draws=DRAWS)
    print(stats[stats.scope.eq('pooled')].to_string(index=False))
    print(ci[ci.arm.str.startswith('C2-')].to_string(index=False))
    print('Paper interpretation',result,flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['synthetic']:selftest()
    elif sys.argv[1:]==['once-after-verified-lock']:analyze()
    else:raise ValueError('choose explicit mode')
