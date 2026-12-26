"""Report all new survey arms, common support, annual quotas and perturbation diagnostics."""
from candidate import allocate,combine,CACHE,CL,meta,probs
from common import stats,OUT,OA,np,pd
from controls import correct
from fits import thin
import joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score,average_precision_score,roc_auc_score

def hit(d,keep):
    b=d.label.eq('SN IIb')
    return dict(slots=int(keep.sum()),hit=int(keep@d.y),IIb=int((keep&b).sum()),
                Ia=int((keep&d.family.eq('Ia')).sum()),otherII=int((keep&~b&d.family.eq('II')).sum()),
                sparse_hit=int((keep&d.n_seen.lt(14))@d.y),sparse_slots=int((keep&d.n_seen.lt(14)).sum()))


def metric(d,arm,**kw):
    s=d[arm]
    top=allocate(s,d.n_seen,d.year)
    met=stats(d.y,d.year,s)
    assert met['hits']==top@d.y
    return dict(arm=arm,**kw,**met,**hit(d,top))


def score_tables():
    rows=[]
    for survey in ['ATLAS','ZTF']:
        for tag in ['14','30','60','90','90_2019','90_2020']:
            d=pd.read_parquet(CACHE/f'{survey}_{tag}.parquet')
            for (target,view),g in d.groupby(['survey','view']):
                for arm in g:
                    if not arm.startswith(('blind_','routed_')) or arm.endswith(('_Ia','_II','_class')) or g[arm].isna().any():
                        continue
                    row=metric(g,arm,origin=survey,target=target,split=tag,view=view)
                    if arm+'_class' in g:
                        dec=g[arm+'_class']
                        row.update(macro3=f1_score(g.family.map(CL.index),dec,average='macro'),
                                   accuracy3=np.mean(g.family.map(CL.index)==dec))
                    rows.append(row)
    pd.DataFrame(rows).to_csv(CACHE/'survey_metrics.csv',index=False)


def triple(a,name):
    return a[[name+'_Ia',name+'_II',name]].values


def build(survey,view,info,curves):
    orig=pd.read_csv(OUT/(survey+'_queue.csv'),index_col='parent',float_precision='round_trip')
    d=orig[['year','n','label','family','y','oid']].copy()
    d['base']=orig['thin' if view=='thin' else 'base']
    for k in ['routed','no_z','flat']:
        d[k]=orig[('thin_' if view=='thin' else '')+k]
    blind,known={},{}
    prev=None
    if survey=='ZTF':
        m=joblib.load(CACHE/'early_flat.joblib')
        visits={k:(thin(curves[k],k) if view=='thin' else curves[k]) for k in d.index}
        x=m.design(visits,info.loc[d.index])
        prev=np.mean([probs(t,x) for t in m.flats],axis=0)
        w=info.loc[d.index].z.notna().values
        np.testing.assert_allclose(prev[w,2],d.flat.values[w],atol=1.e-10,rtol=0)
    days=[30,60,90] if survey=='ZTF' else [90]
    for day in days:
        q=pd.read_parquet(CACHE/f'{survey}_{day}.parquet')
        q=q[q.view==view].loc[d.index]
        d['n_seen']=q.n_seen
        d['has_z']=q.has_z
        d['blind_'+str(day)]=q.blind_blend
        d['routed_'+str(day)]=q.routed_blend
        blind[day]=[triple(q,'blind_blend')]
        known[day]=[triple(q,'routed_blend')]
        if survey=='ZTF':
            a=pd.read_parquet(CACHE/f'special_{day}_{view}.parquet').loc[d.index]
            blind[day].append(triple(a,'original_blind_blend'))
            known[day].append(triple(a,'original_routed_blend'))
            for key in ['blind_boundary','routed_boundary','expanded_routed_blend','expanded_blind_blend',
                        'original_routed_blend','original_blind_blend']:
                d[key+'_'+str(day)]=a[key]
    ok=d.has_z.values
    for key,mask in [('final',ok),('blind',np.zeros(len(d),bool))]:
        p=combine(survey,mask,blind,known,prev)
        assert np.allclose(p.sum(1),1.)
        d[key]=p[:,2]
        d[key+'_Ia'],d[key+'_II']=p[:,0],p[:,1]
        d[key+'_class']=p.argmax(1)
        d[key+'_rank']=d.groupby('year')[key].rank(ascending=False,method='max')
        if survey=='ZTF':
            prefix='routed' if key=='final' else 'blind'
            risk=d[[prefix+'_boundary_'+str(t) for t in days]].mean(axis=1)
            d[key+'_penalty']=d[key]*(1-risk)
    np.testing.assert_allclose(d.loc[~ok,'blind'],d.loc[~ok,'final'])
    assert d.index.is_unique
    return d


def report():
    info,curves=meta()
    qrows,policies,compare,extra,operating=[],[],[],[],[]
    for survey in ['ZTF','ATLAS']:
        for view in ['base','thin']:
            d=build(survey,view,info,curves)
            if view=='base':
                assert d.n.eq(d.n_seen).all()
            primary=['base','routed','no_z','flat','final','blind','routed_90','blind_90']
            if survey=='ZTF':
                primary+=['final_penalty','blind_penalty']
            for a in primary:
                r=metric(d,a,survey=survey,view=view)
                if a+'_class' in d:
                    dec=d[a+'_class']
                    r.update(macro3=f1_score(d.family.map(CL.index),dec,average='macro'),
                        accuracy3=np.mean(d.family.map(CL.index)==dec),callF1=f1_score(d.y,dec==2),
                        callTP=int((dec==2)@d.y),callFP=int((dec==2)@(1-d.y)))
                qrows.append(r)
                for quota in [0,2,3,4]:
                    keep=allocate(d[a],d.n_seen,d.year,sparse_slots=quota)
                    if quota==3:
                        d[a+'_reserve']=keep
                    for year,g in [('all',d),*list(d.groupby('year'))]:
                        policies.append(dict(survey=survey,view=view,arm=a,year=year,reserved=quota,
                             positives=g.y.sum(),sparse=int(g.n_seen.lt(14)@g.y),**hit(g,keep.loc[g.index])))
                if view=='base':
                    b=d.groupby(a).y.agg(['size','sum']).sort_index(ascending=False).cumsum()
                    b['fp']=b['size']-b['sum']
                    b['precision']=b['sum']/b['size']
                    at=b[b['sum']>=.6*d.y.sum()].iloc[0]
                    operating.append(dict(survey=survey,arm=a,tp60=at['sum'],fp60=at.fp,precision60=at.precision,
                        recall_at_70=b.loc[b.precision>=.70,'sum'].max()/d.y.sum(),
                        hit_2pct=b.loc[b.fp<=(len(d)-d.y.sum())*.02,'sum'].max()))
            d.to_csv(CACHE/(('queue_' if view=='base' else 'thin_')+survey+'.csv'))
            if view=='thin':
                continue
            evidence=pd.read_csv(OA/'results/evidence.csv',index_col='parent').loc[d.index]
            for group,g in [('sparse',d[d.n_seen<14]),('dense',d[d.n_seen>=14]),('no_conflict',d[~evidence.cross_boundary]),
                            ('z_present',d[d.has_z]),('z_absent',d[~d.has_z]),('Ibc_IIb',d[(d.y==1)|d.label.eq('SN IIb')])]:
                if g.y.nunique()<2:
                    continue
                for a in primary:
                    extra.append(metric(g,a,survey=survey,group=group))
            if survey=='ZTF':
                for z in [False,True]:
                    panel='z' if z else 'noz'
                    g=d.join(correct(z),on='oid',how='inner',validate='1:1')
                    assert g.y.eq(g.Label.eq(4)).all()
                    g['final']=g['final' if z else 'blind']
                    g['core']=g['routed_90' if z else 'blind_90']
                    g.to_csv(CACHE/f'matched_{panel}.csv')
                    for a in ['pSNIbc','prior_corrected','base','routed' if z else 'no_z','core','final']:
                        compare.append(metric(g,a,panel=panel))
    for name,rows in [('candidates',qrows),('policies',policies),('matched',compare),('strata',extra),('operating',operating)]:
        pd.DataFrame(rows).to_csv(CACHE/(name+'.csv'),index=False)
    print(pd.DataFrame(qrows)[['survey','view','arm','AP','Brier','R02','hit','sparse_hit','IIb']].round(4).to_string(index=False))
    print(pd.DataFrame(compare)[['panel','arm','AP','Brier','R02','hit']].round(4).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        report()
        score_tables()
