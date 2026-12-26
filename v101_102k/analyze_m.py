"""Every evaluation retains the original cohort. Shared-support estimates are a separate check."""
from math_m import *
def predictions(ids):
    out={};kind={}
    for source in ['pred','augmented','policies','host_pred']:
        Q=np.load(D/(source+'.npz'));assert np.array_equal(Q['ids'],ids)
        for key in Q.files[1:]:
            assert key not in out
            out[key]=Q[key];kind[key]=source
    for tag,k in [('compact','H__compact'),('hier','H__11111')]:
        out[tag]=np.load(L/'pred.npz')[k];kind[tag]='benchmark'
    return out,kind
def main():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];ids=p.index.to_numpy(str);m=len(t);fold=p.fold.to_numpy()
    vols=[sum((fold==k)&(ref[sp,3]==2)) for k in range(5)]
    assert sum(vols)==21
    out,kind=predictions(ids)
    main='pool_adaptive_71'
    ordinary=p.subtype.isin(['SN Ib','SN Ic']).to_numpy()
    checks=[];rows=[];sub=[];effects=[];rank=[];both=[];alerts=[]
    bounds={'recall':(.6,1),'precision_083':(.7,1),'AP':(.65,1),'macro_F1':(.8,1),'loss':(.6,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.6,1)}
    for key,w in out.items():
        v=ref.copy();v[sp]=w;ok=w[:,3]>=0
        assert np.isnan(w[~ok,:3]).all() and np.isfinite(w[ok]).all()
        np.testing.assert_allclose(w[ok,:3].sum(1),1,atol=1.e-8)
        for name,u in [('sparse',sp),('combined',np.ones(len(y),bool))]:
            r=metrics(y[u],v[u]);accepted=v[u,3]>=0
            rows.append(dict(key=key,group=kind[key],population=name,accuracy=np.mean(y[u]==v[u,3]),AP_all=average_precision_score(y[u]==2,np.nan_to_num(v[u,2],nan=-1.)),recall_II=np.mean(v[u&(y==1),3]==1),**r))
            rules={c:(r[c]-b)*d>=0 for c,(b,d) in bounds.items()}
            assert sum(rules.values())==r['gates']
            checks.append(dict(key=key,population=name,**rules,full=accepted.all(),passed=accepted.all() and all(rules.values())))
        rank.append(dict(key=key,**frontier(t,w,fold,ids,vols),tp12=cap(t,w[:,2],12),tp17=cap(t,w[:,2],17)))
        base=out['H'];a=w[:,3]==2;b=base[:,3]==2
        alerts.append(dict(key=key,gain=sum(a&~b&(t==2)),lost=sum(~a&b&(t==2)),add_false=sum(a&~b&(t!=2)),drop_false=sum(~a&b&(t!=2)),ordinary=sum(ordinary&a),ib=sum(a&p.subtype.eq('SN Ib')),ic=sum(a&p.subtype.eq('SN Ic'))))
        for label,mask in [('ordinary',ordinary),('other_Ibc',(t==2)&~ordinary)]+[(str(k),p.source.to_numpy()==k) for k in p.source.unique()]+[(f'fold{k}',fold==k) for k in range(5)]:
            u=mask&ok
            sub.append(dict(key=key,subset=label,n=mask.sum(),scored=u.sum(),ibc=sum(mask&(t==2)),tp=sum(mask&a&(t==2)),fp=sum(mask&a&(t!=2)),AP=average_precision_score(t[u]==2,w[u,2]) if len(np.unique(t[u]))>1 else np.nan))
    tab=table(rows,'metrics');table(checks,'gates');table(rank,'frontier');table(alerts,'changes');table(sub,'subsets')
    g=tab[tab.population=='sparse'].set_index('key')
    print(g.loc[['H','compact',main,'pool_adasyn_71','pool_natural_71','flat_adaptive_71','d14_3','d14_4','after_first','all90'],['supported','TP','FP','AP','low','macro_F1','loss']].round(4),flush=True)
    cache={};wt=weights(t)
    def calc(name):
        if name not in cache:
            a=distribution(t,out[name],wt);cache[name]=a
            np.testing.assert_allclose(a[0],g.loc[name,M].to_numpy(float),atol=1.e-8)
        return cache[name]
    def contrast(q,b):
        v=calc(q)-calc(b);tag=dict(key=q,base=b);summary(v,tag,effects)
        lo,hi=np.quantile(v[1:,0],[.025,.975]);effects.append(dict(**tag,endpoint='AP95',delta=v[0,0],level=.95,lo=lo,hi=hi))
        u=(out[q][:,3]>=0)&(out[b][:,3]>=0)
        for name in [b,q]:
            r=metrics(t[u],out[name][u]);both.append(dict(**tag,arm=name,n=sum(u),**r))
    for q in out:
        if (kind[q] in ('pred','benchmark') or q.endswith('_71') and q.startswith(('pool','flat'))) and q!='H':contrast(q,'H')
        if q.endswith('_71') and q.startswith(('pool','flat')) and 'natural' not in q:contrast(q,q.split('_')[0]+'_natural_71')
    for q,b in [(main,'compact'),(main,'pool_random_71'),(main,'pool_adasyn_71'),(main,'pool_gp_71'),(main,'pool_adaptive_copy_71'),('flat_adaptive_71','flat_adasyn_71'),('d14_4','d14_3'),('d30_4','d30_3'),('early_first','d14_3'),('early_opposite','d14_3'),('early_same','d14_3'),('early_opposite','early_same'),('after_first','direct'),('after_opposite','direct'),('after_same','direct'),('after_opposite','after_same')]:contrast(q,b)
    table(effects,'effects');table(both,'shared')
    a=csv('forecast');q=[]
    for name,mask in [('all',np.ones(len(a),bool)),('Ibc',a.Ibc)]:
        v=a[mask];u=v.groupby('oid').z
        q.append(dict(subset=name,n=v.oid.nunique(),points=len(v),within_1=u.apply(lambda x:(x.abs()<=1).mean()).mean(),within_196=u.apply(lambda x:(x.abs()<=1.96).mean()).mean(),median_abs_z=v.z.abs().median()))
    table(q,'posterior_check')
    print('done',len(tab),len(effects))
if __name__=='__main__':main()
