"""All metrics on actual development subjects, paired intervals and cost diagnostics."""
from base_n import *
def predictions(ids):
    out={};kind={}
    for source in ['augment','replay','secondary']:
        z=np.load(D/(source+'.npz'))
        assert np.array_equal(z['ids'],ids)
        for key in z.files[1:]:
            assert key not in out
            out[key]=z[key];kind[key]=source
    return out,kind
def run():
    h,y,sp,ref=data();p=h[sp];t=y[sp];ids=p.index.to_numpy(str);m=len(t);fold=p.fold.to_numpy()
    vols=[sum((fold==k)&(ref[sp,3]==2)) for k in range(5)]
    assert sum(vols)==21
    out,kind=predictions(ids)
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
        base=out['raw_H'];a=w[:,3]==2;b=base[:,3]==2
        alerts.append(dict(key=key,gain=sum(a&~b&(t==2)),lost=sum(~a&b&(t==2)),add_false=sum(a&~b&(t!=2)),drop_false=sum(~a&b&(t!=2)),ordinary=sum(ordinary&a),ib=sum(a&p.subtype.eq('SN Ib')),ic=sum(a&p.subtype.eq('SN Ic'))))
        for label,mask in [('Ib',p.subtype.eq('SN Ib').to_numpy()),('Ic',p.subtype.eq('SN Ic').to_numpy()),('ordinary',ordinary),('other_Ibc',(t==2)&~ordinary)]+[(str(k),p.source.to_numpy()==k) for k in p.source.unique()]+[(f'fold{k}',fold==k) for k in range(5)]:
            u=mask&ok
            sub.append(dict(key=key,subset=label,n=mask.sum(),scored=u.sum(),ibc=sum(mask&(t==2)),tp=sum(mask&a&(t==2)),fp=sum(mask&a&(t!=2)),AP=average_precision_score(t[u]==2,w[u,2]) if len(np.unique(t[u]))>1 else np.nan))
    tab=table(rows,'metrics');table(checks,'gates');table(rank,'frontier');table(alerts,'changes');table(sub,'subsets')
    g=tab[tab.population=='sparse'].set_index('key')
    focus=['raw_H','compact_H','native','copy','gp','sed','likelihood186']+['raw_extra_'+k for k in ['prefix','first','same','opposite','sed','bellman','timeout','yield']]+['compact_extra_same','compact_extra_sed','balanced_extra_sed']
    print(g.loc[focus,['supported','TP','FP','AP','low','macro_F1','loss']].round(4),flush=True)
    z=pd.concat([csv('timing'),csv('fallback')],ignore_index=True)
    u={a+'_'+b:x.set_index('oid').loc[ids] for (a,b),x in z.groupby(['context','policy'])}
    cost=[];inter=[];draws=[];rng=np.random.default_rng(7310)
    for name,r in u.items():
        use=(r.success&r['update'].notna()).to_numpy()
        q=r.prior.to_numpy()[use];s=r['update'].to_numpy()[use];label=t[use]==2
        if len(q):
            v=np.log2(np.where(label,s,1-s).clip(1.e-10)/np.where(label,q,1-q).clip(1.e-10))
            lo,hi=np.quantile(v[rng.integers(len(v),size=(2000,len(v)))].mean(1),[.025,.975])
            draws.append(dict(arm=name,n=len(q),ibc=sum(label),predicted=r.bits.to_numpy()[use].mean(),realized=v.mean(),lo=lo,hi=hi,Ibc_mean=v[label].mean() if label.any() else np.nan))
        cost.append(dict(arm=name,ready=r.ready.sum(),attempt=r.attempt.sum(),success=r.success.sum(),ibc=sum(r.success&(t==2)),ordinary=sum(r.success&ordinary),total=r['count'].sum(),known=r.seconds.notna().sum(),equal210=sum(r.seconds==210),known_seconds=r.seconds.sum(),median_wait=r.wait.median() if r.attempt.any() else np.nan))
    table(cost,'cost');table(draws,'information')
    freq=[];r=csv('gains')
    for (context,seed),v in r.groupby(['context','seed']):
        best=v.loc[v.groupby('oid').bits.idxmax()]
        real=v[v.band!='i'];opt=real.loc[real.groupby('oid').utility.idxmax()]
        for name,a in [('simulated_equal_availability',best),('requested',opt)]:
            for slot,b in a.groupby('slot'):
                freq.append(dict(context=context,seed=seed,objective=name,slot=slot,band=b.band.iloc[0],n=len(b),bits=b.bits.mean(),min_day=b.start.iloc[0]))
    table(freq,'frequency')
    wt=weights(t);cache={}
    def calc(key):
        if key not in cache:
            d=distribution(t,out[key],wt)
            np.testing.assert_allclose(d[0],g.loc[key,M].to_numpy(float),atol=1.e-8)
            cache[key]=d
        return cache[key]
    def paired(a,b,v,group='all'):
        tag=dict(key=a,base=b,group=group)
        summary(v,tag,effects)
        lo,hi=np.quantile(v[1:,0],[.025,.975])
        effects.append(dict(**tag,endpoint='AP95',delta=v[0,0],level=.95,lo=lo,hi=hi))
    pairs=[('sed',b) for b in ['native','copy','gp','adasyn','raw_H','compact_H']]
    pairs+=[(v,'raw_H') for v in ['likelihood186','likelihood812','half','strict','weather','sed211','sed419']]
    for model in ['raw_','compact_','balanced_']:
        for ctx in ['replace_','delay1_','delay3_','extra_']:
            x=model+ctx
            for other in ['same','first','prefix','availability','information','opposite']:
                pairs.append((x+'sed',x+other))
            if ctx=='replace_':pairs.append((x+'sed',model+'extra_prefix'))
        x=model+'extra_'
        for v in ['bellman','timeout','yield','sed812']:
            pairs.extend([(x+v,x+b) for b in ['same','first','sed']])
        pairs.append((x+'same',x+'prefix'))
        if model!='raw_':
            for v in ['same','sed','bellman']:pairs.append((x+v,'raw_extra_'+v))
    for a,b in pairs:
        paired(a,b,calc(a)-calc(b))
        valid=(out[a][:,3]>=0)&(out[b][:,3]>=0)
        for key in [a,b]:
            both.append(dict(key=key,contrast=a,base=b,n=sum(valid),**metrics(t[valid],out[key][valid])))
    print('paired comparisons',len(pairs),flush=True)
    for arm in ['sed','bellman','timeout','yield']:
        for refname in ['same','first']:
            a0='extra_'+arm;b0='extra_'+refname
            x=u[a0];y0=u[b0];pair=(x.seconds==210)&(y0.seconds==210)
            for tag,subset in [('same_cost',pair),('both_delivered',pair&x.success&y0.success),('close',pair&(abs(x.elapsed-y0.elapsed)<=2))]:
                sub0=subset.to_numpy()
                if sum(t[sub0]==2)<10:continue
                tw=weights(t[sub0])
                for model in ['raw_','compact_','balanced_']:
                    a=model+a0;b=model+b0;v={}
                    for key in [a,b]:
                        w=out[key][sub0];s=t[sub0]
                        inter.append(dict(key=key,contrast=a,base=b,group=tag,**metrics(s,w)))
                        if tag=='same_cost':v[key]=distribution(s,w,tw)
                    if tag=='same_cost':paired(a,b,v[a]-v[b],tag)
    table(effects,'paired');table(both,'shared');table(inter,'matched')
    print('scorecards',len(tab),'passed',sum(tab.passes),flush=True)
if __name__=='__main__':run()
