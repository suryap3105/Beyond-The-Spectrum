"""Decision audit. Only the retrospective rows use the later labels to set a threshold."""
from precision_metrics import *
from uncertainty import paired
from threadpoolctl import threadpool_limits

def prob(d,k):
    return d[[k+'_Ia',k+'_II',k]].to_numpy()

def read(name,d):
    a=pd.read_csv(DEST/(name+'.csv'),index_col='parent',float_precision='round_trip')
    assert a.index.is_unique and set(a.index)==set(d.index)
    return a.loc[d.index]

def ranks(d):
    f=read('pair_all',d)
    b=read('screen',d)
    yield 'original',prob(d,'final')
    yield 'original_blind',prob(d,'blind')
    yield 'fixed',prob(f,'fixed')
    yield 'free',prob(f,'free')
    yield 'screen',b[['Ia','II','Ibc']].values
    for name in ['rankers','polished']:
        path=DEST/(name+'.parquet')
        if not path.exists():
            continue
        m=pd.read_parquet(path).loc[d.index]
        for k in m:
            if not k.endswith(('_Ia','_II')):
                yield k,prob(m,k)
    if (DEST/'late.csv').exists():
        yield 'late',read('late',d)[['Ia','II','Ibc']].values

def assemble(d):
    models=dict(ranks(d))
    for name,q in list(models.items()):
        if name=='original':
            continue
        models['mean_'+name]=(q+models['original'])/2
    models['panel']=(models['fixed']+models['original']+models['screen'])/3
    return models

def detailed(d,out,s):
    d=pd.concat([d,pd.DataFrame(out,index=d.index)],axis=1)
    d['catalog']=cohort().catalog
    d['status']=np.select([d.preserve,d.old_cut,d.y.eq(1)],['retained_reference','false_reference','missed_reference'],default='negative')
    d['sparse']=d.n.lt(14)
    d['kind']=np.where(d.label=='SN IIb','IIb',d.family)
    d['fixed_ratio']=s['fixed']
    d['screen_ratio']=s['screen']
    d['panel_ratio']=s['panel']
    bank=pd.read_parquet(DEST/'sed_base.parquet').loc[d.index]
    d['template_prefers_IIb']=bank.sed_IIb_Ibc_loss<0
    d['template_prefers_Ia']=bank.sed_Ia_Ibc_loss<0
    physics=pd.read_parquet(CACHE/'90_base.parquet').loc[d.index]
    physics.update(pd.read_parquet(DEST/'z_90_base.parquet'),overwrite=False)
    for key,col in [('cool_gain','cool_gain'),('salt_advantage','arn_loss'),('plateau_advantage','plateau_loss')]:
        def val(name):
            return physics['known_'+name].fillna(physics['free_'+name])
        v=val(col)
        if key=='salt_advantage':
            v-=val('salt_loss')
        if key=='plateau_advantage':
            v=val('arn_loss')-v
        d[key]=v
    d['z_source']=np.select([d.has_z,d.catalog.notna()],['original','supplement'],default='unknown')
    cols=['oid','year','kind','label','status','n','sparse','z_source','old_cost','final','fixed_ratio',
          'screen_ratio','panel_ratio','template_prefers_IIb','template_prefers_Ia','cool_gain','salt_advantage','plateau_advantage',
          'screen','mean_screen','panel','fixed','free']
    d[cols].to_csv(DEST/'review.csv')
    d.loc[d.status=='false_reference',cols].sort_values('panel_ratio').to_csv(DEST/'false_positives.csv')
    ref=pd.read_csv(DEST/'decisions_by_parent.csv',index_col='parent').loc[d.index]
    d['recovered']=ref.pool_mild_sparse_old>1.
    d['veto_keep']=ref.consensus&d.old_cut
    d['ref36']=ref.reference_at_36
    d['ref_group']=np.select([d.ref36&d.y.eq(0),d.old_cut&d.y.eq(0),d.preserve,d.y.eq(1)],
                        ['fp36','other27','preserve','missed'],default='negative')
    d['kept_fp']=d.old_cut&d.y.eq(0)&d.recovered
    d['new_fp']=~d.old_cut&d.y.eq(0)&d.recovered
    audit=d.groupby(['ref_group','kind']).agg(N=('y','size'),sparse=('sparse','sum'),known=('has_z','sum'),
         template_IIb=('template_prefers_IIb','sum'),old_cost=('old_cost','sum'),veto=('veto_keep','sum'),
         new_cost=('recovered','sum'),kept_fp=('kept_fp','sum'),new_fp=('new_fp','sum'))
    audit.to_csv(DEST/'difficult.csv')
    print(audit.to_string(),flush=True)
    d.loc[d.ref_group=='fp36',cols+['recovered','veto_keep']].sort_values('final',ascending=False).to_csv(DEST/'review_36.csv')
    diag=d[d.status!='negative'].groupby(['status','kind']).agg(
        n=('n','size'),sparse=('sparse','sum'),visits=('n','median'),has_z=('has_z','sum'),
        prefers_IIb=('template_prefers_IIb','sum'),prefers_Ia=('template_prefers_Ia','sum'),
        shock=('cool_gain','median'),salt=('salt_advantage','median'),plateau=('plateau_advantage','median'),
        cost=('old_cost','sum'),screen=('screen','sum'),mean_screen=('mean_screen','sum'),panel=('panel','sum'))
    diag.to_csv(DEST/'diagnosis.csv')
    print(diag.round(3).to_string(),flush=True)
    slices=[]
    for name,v in out.items():
        if name not in ['original','screen','mean_screen','panel','fixed','free','mean_fixed','late','mean_late']:
            continue
        for group,mask in [('all',d.n>0),('sparse',d['sparse']),('dense',~d['sparse']),('original_z',d.has_z),
                           ('missing_z',~d.has_z)]+[(str(year),d.year==year) for year in sorted(d.year.unique())]:
            sub=d.loc[mask]
            slices.append(dict(arm=name,group=group,N=len(sub),ibc=sub.y.sum(),nIIb=sub.kind.eq('IIb').sum(),
                               **decision(sub,np.asarray(v)[mask])))
    pd.DataFrame(slices).to_csv(DEST/'cost_strata.csv',index=False)

def main(quick=False):
    tr=cohort().query("status=='train'")
    prior=tr.family.value_counts(normalize=True).reindex(['Ia','II','Ibc']).values
    d=baseline()
    data=assemble(d)
    rows=[]
    tests=[]
    scores={}
    calls={}
    for name,q in data.items():
        np.testing.assert_allclose(q.sum(1),1.)
        score=cost_ratio(q,prior)
        scores[name]=score
        calls[name]=score>1.
        r=metric(d,q[:,2],name)
        cost=decision(d,calls[name])
        r.update({'c_'+k:v for k,v in cost.items()})
        for var,v in [('prob',q[:,2]),('ratio',score)]:
            # Explicitly post hoc. Never fit or store this cutoff in a classifier.
            keep=v>=min(v[d.preserve])
            z=decision(d,d.old_cut&keep)
            r['veto_'+var]=z['fp']
            tests.append(dict(arm=name,score=var,rule='retain_original_in_queue',**z))
            for n in [20,27,36,49]:
                threshold=np.sort(v[d.y==0])[::-1][n]
                b=decision(d,v>threshold)
                tests.append(dict(arm=name,score=var,rule='cap'+str(n),**b))
            t=np.sort(v[d.y==1])[::-1][64]
            tests.append(dict(arm=name,score=var,rule='any65',**decision(d,v>=t)))
        rows.append(r)
    assert np.array_equal(calls['original'],d.old_cost)
    frame=pd.DataFrame(rows)
    frame.to_csv(DEST/'trade.csv',index=False)
    table=pd.DataFrame(tests)
    table.to_csv(DEST/'retrospective.csv',index=False)
    cols=['arm','AP','Brier','fp','retained','tp20','tp27','c_tp','c_fp','c_retained','c_IIb','c_sparse','veto_ratio','veto_prob']
    def report(df):
        print(df[cols].round(4).to_string(index=False),flush=True)
    report(frame[frame.arm.isin(['original','original_blind','fixed','free','screen','mean_screen','panel','mean_fixed','late','mean_late'])])
    for df in [frame.sort_values(['c_fp','c_tp'],ascending=[True,False]).query('c_tp>55').head(7),
               frame.sort_values(['veto_ratio','veto_prob']).head(4),frame.sort_values('fp').head(4)]:
        report(df)
    print('Retrospective',flush=True)
    for rule in ['cap20','cap36','any65','retain_original_in_queue']:
        print(table.query('rule==@rule').sort_values(['tp','fp','retained'],ascending=[False,True,False]).head(2).to_string(index=False),flush=True)
    detailed(d,calls,scores)
    if not quick:
        compare=['screen','mean_screen','panel']
        for k in compare:
            d[k]=data[k][:,2]
        pd.DataFrame(paired(d,d.year.values,'ZTFlater','final',compare)).to_csv(DEST/'cost_intervals.csv',index=False)

if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        main('--quick' in sys.argv)
