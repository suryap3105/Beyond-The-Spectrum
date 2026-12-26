"""Secondary ablations and capacity controls. Keep them separate from locked scores."""
from guard_m import *
def run():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];f=p.fold.to_numpy();ids=p.index.to_numpy(str)
    vols=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    z={};score=[];bud=[];effect=[];equal=[];history=[];slices=[]
    for label in ['refined','follow','smooth']:
        a=np.load(D/(label+'.npz'));assert np.array_equal(a['ids'],ids)
        for name in a.files[1:]:z[name]=a[name]
    z['old_hierarchy']=np.load(L/'pred.npz')['H__11111']
    ordinary=p.subtype.isin(['SN Ib','SN Ic']).to_numpy()
    for key,v in z.items():
        q=ref.copy();q[sp]=v;ok=v[:,3]>=0
        valid_score(v,ok)
        for pop,mask in [('sparse',sp),('combined',np.ones(len(h),bool))]:
            r=metrics(y[mask],q[mask]);score.append(dict(key=key,population=pop,**r))
        bud.append(dict(key=key,ordinary=sum((v[:,3]==2)&ordinary),**frontier(t,v,f,ids,vols)))
        for name,b in [(k,p.source.to_numpy()==k) for k in p.source.unique()]+[(f'fold{k}',f==k) for k in range(5)]:
            s=metrics(t[b],v[b]);slices.append(dict(key=key,subset=name,**s))
    m=table(score,'alternatives');table(bud,'operating');table(slices,'secondary_slices')
    print(m[(m.population=='sparse')&(m.key.str.contains('same|refit|smooth|match_|adaptive'))][['key','TP','FP','AP','low','macro_F1','loss']].round(4).to_string(index=False),flush=True)
    wt=weights(t);cache={}
    def dist(k):
        if k not in cache:cache[k]=distribution(t,z[k],wt)
        return cache[k]
    def interval(a,b,d,group='all'):
        q=dict(key=a,base=b,group=group);summary(d,q,effect)
        lo,hi=np.quantile(d[1:,0],[.025,.975]);effect.append(dict(**q,endpoint='AP95',delta=d[0,0],level=.95,lo=lo,hi=hi))
    for a in z:
        if a!='raw_H':interval(a,'raw_H',dist(a)-dist('raw_H'))
    for a,b in [('smooth','old_hierarchy'),('residual_refit_fixed','residual_adaptive_fixed'),('residual_match_fixed','residual_match_copy_fixed'),('pool_match_fixed','pool_match_copy_fixed'),('pool_refit_fixed','pool_adaptive_fixed'),('compact_H_same','compact_H'),('compact_after_same','compact_direct'),('compact_after_same','raw_after_same'),('compact_after_same','compact_after_opposite'),('raw_H_same','raw_H_opposite')]:
        interval(a,b,dist(a)-dist(b))
    r=csv('attempts');u={tag:q.set_index('oid').loc[ids] for tag,q in r.groupby('tag')}
    same=u['after_same'];op=u['after_opposite'];pair=(same.equal210&op.equal210).to_numpy()
    for tag,b in [('common_cost',pair),('within_2d',pair&(abs(same.elapsed-op.elapsed).to_numpy()<=2)),('both_returned',pair&(same.returned&op.returned).to_numpy())]:
        sample=weights(t[b]);d={}
        for key in ['raw_direct','raw_after_same','raw_after_opposite','compact_direct','compact_after_same','compact_after_opposite']:
            q=z[key][b];equal.append(dict(key=key,group=tag,ordinary=sum((q[:,3]==2)&ordinary[b]),**metrics(t[b],q)))
            d[key]=distribution(t[b],q,sample)
        for method in ('raw','compact'):
            a=method+'_after_same'
            for base in [method+'_direct',method+'_after_opposite']:interval(a,base,d[a]-d[base],tag)
    table(effect,'secondary_effects');table(equal,'cost_controls')
    for tag,v in u.items():
        for subset,mask in [('all',np.ones(len(p),bool)),('Ibc',t==2),('ordinary',ordinary)]:
            s=v[mask];history.append(dict(arm=tag,subset=subset,n=sum(mask),tried=s.attempt.sum(),returned=s.returned.sum(),known210=s.equal210.sum(),median_delay=s.additional_delay[s.attempt].median(),median_day=s.elapsed[s.attempt].median()))
    table(history,'visit_cost')
    g=csv('metrics');q=g[(g.population=='sparse')&(g.group=='augmented')].copy()
    q['family']=q.key.str.rsplit('_',n=1).str[0]
    table(q.groupby('family').agg(n=('AP','size'),mean_AP=('AP','mean'),min_AP=('AP','min'),max_AP=('AP','max'),mean_TP=('TP','mean'),mean_FP=('FP','mean'),mean_low=('low','mean'),macro=('macro_F1','mean')).reset_index(),'seeds')
    print('secondary',len(m),'effects',len(effect),flush=True)
if __name__=='__main__':run()
