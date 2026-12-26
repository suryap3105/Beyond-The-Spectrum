"""Re-score the final policy with fewer redshifts and after deterministic visit thinning."""
from precision_robust import make_data
from precision_inference import confirm_scores,sparse_support,checkpoint
from precision_policy import rules
from precision_metrics import *
from precision_trade import prob
from precision_data import meta,thin,threadpool_limits

def run():
    d=baseline()
    p=cohort().loc[d.index]
    _,c=meta()
    head,_=checkpoint('screen')
    prior=head.prior
    cases=[]
    ref=pd.read_csv(DEST/'final_by_parent.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    for name in ['base','original_input','thin']:
        view='thin' if name=='thin' else 'base'
        frame=pd.read_parquet(DEST/f'calls_{name}.parquet').loc[d.index]
        q=d if view=='base' else pd.read_csv(CACHE/'thin_ZTF.csv',index_col='parent',float_precision='round_trip').loc[d.index]
        before=prob(q,'final')
        n=q.n_seen
        cols=['Ia','II','Ibc']
        m={k:frame[k][cols].values for k in ['free','fixed','screen']}
        risk=q[['routed_boundary_'+str(day) for day in [30,60,90]]].mean(axis=1).values
        old=rules(before,m['screen'],m['fixed'],prior,risk,n)['pool_mild_sparse_old']
        x,t,sed=make_data(p,view,name!='original_input')
        low=d.index[n<14]
        h=p.loc[low].copy()
        if name!='original_input':
            h['z']=h.catalog
        v={k:thin(c[k],k) if name=='thin' else c[k] for k in low}
        assert all(len(v[k])==n[k] for k in low)
        s=pd.Series(0.,index=d.index)
        print('Replay',name,len(low),flush=True)
        s.loc[low]=sparse_support(x.loc[low],[a.loc[low] for a in t],sed.loc[low],v,h,prior)
        new=confirm_scores(old,s,prob(q,'blind'),m['free'],m['fixed'],prior,n)
        if name=='base':
            np.testing.assert_allclose(ref.new_ratio,new,rtol=1.e-9,atol=1.e-10)
        res=pd.DataFrame(dict(n=n,score=new,sparse_support=s,call=new>1),index=d.index)
        res.to_csv(DEST/f'confirmed_{name}.csv')
        for key,score in [('older',cost_ratio(before,prior)),('intermediate',old),('confirmed',new)]:
            a=dict(panel=name,arm=key,AP=average_precision_score(d.y,score),**decision(d,score>1))
            print(name,key,'TP',a['tp'],'FP',a['fp'],flush=True)
            cases.append(a)
    pd.DataFrame(cases).to_csv(DEST/'confirmed_stress.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
