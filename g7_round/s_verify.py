"""Audit the completed development outputs without any refitting or inference."""
from s_select import *
from scipy.stats import binomtest
from collections import Counter
from itertools import combinations
import json
def match(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-11,equal_nan=True)

def wilson(a,n,conf=.95):
    return tuple(binomtest(int(a),int(n)).proportion_ci(conf,method='wilson')) if n else (np.nan,np.nan)
def topids(vals,k):
    ranked=vals.dropna().sort_values(ascending=False,kind='stable')
    if len(ranked)<=k:return ranked.index
    return ranked[ranked.gt(ranked.iloc[k])].index
def get_rows(q,key):
    if key=='pooled':return q
    col,s=key.split('=',1)
    return q[q[col].astype(str).eq(s)]
def checkactual(q,dest,caps):
    ledger=pd.read_parquet(dest/'ledger.parquet')
    assert ledger.index.equals(q.index)
    for col in ['kind','year','supported','admit','sparse','bands','C1','C2']:
        assert ledger[col].equals(q[col])
    table=pd.read_csv(dest/'summary.csv')
    a=pd.read_csv(dest/'losses.csv')
    b=pd.read_csv(dest/'contamination.csv')
    miss=pd.read_csv(dest/'missed_ibc.csv')
    recovery=[]
    for arm in cfg['arm_order']:
        pred=q[arm]
        names=set()
        for y,k in caps.items():
            x=pred[q.year==y]
            names.update(topids(x,k))
        keep=pd.Series(q.index.isin(names),index=q.index)
        assert ledger[arm+'_reviewed'].equals(keep)
        ibc=q.kind.eq(1)
        who=miss[miss.arm==arm].set_index('parent',verify_integrity=True)
        assert set(who.index)==set(q.index[ibc&~keep])
        for name,v in who.iterrows():
            obj=q.loc[name]
            peers=pred[q.year.eq(obj.year)]
            if not obj.admit:assert v.reason=='gate'
            elif not obj.supported:assert v.reason=='fit'
            else:
                r=int(peers.ge(obj[arm]).sum())
                best=int(peers.gt(obj[arm]).sum())+1
                k=caps[obj.year]
                assert (v.worst,v.best,v.distance)==(r,best,r-k)
                cat='straddling_tie' if best<=k else '1-25' if r<=k+25 else '26-50' if r<=k+50 else '51-100' if r<=k+100 else '101+'
                assert cat==v.reason
        for t in table[table.arm.eq(arm)].itertuples():
            sub=get_rows(q,t.scope)
            selected=keep.loc[sub.index]
            f=sub.kind.eq(1)
            n=len(sub);c=int(f.sum());k=int(selected.sum());j=int((selected&f).sum())
            assert n>0 and (n,c,k,j,k-j)==(t.n,t.ibc,t.reviews,t.tp,t.fp)
            for col,x,z in [('precision',j,k),('recall',j,c),('prevalence',c,n)]:
                match([getattr(t,col),getattr(t,col+'_lo'),getattr(t,col+'_hi')],[x/z if z else np.nan,*wilson(x,z)])
            if c and k:
                l,u=wilson(j,k,.975);bl,bu=wilson(c,n,.975)
                match([t.enrichment,t.enrichment_lo,t.enrichment_hi],[j*n/k/c,l/bu,u/bl])
            controls=b[b.scope.eq(t.scope)&b.arm.eq(arm)]
            for row in controls.itertuples():
                cat={'other_Ia':0,'IIb':2,'peculiar_Ia':3,'other_II':4}[row.subtype]
                assert int((sub.kind.eq(cat)&selected).sum())==row.x and row.n==(k-j if row.denominator=='controls_only' else k)
            lost=a[a.scope.eq(t.scope)&a.arm.eq(arm)]
            subloss=who.loc[who.index.intersection(sub.index)]
            for row in lost.itertuples():
                assert int(subloss.reason.eq(row.reason).sum())==row.x
                assert row.n==(len(subloss) if row.denominator=='all_missed' else int((~subloss.reason.isin(['fit','gate'])).sum()))
    for coll in [a,b]:
        for r in coll.itertuples():
            match([r.lo,r.hi],wilson(r.x,r.n))
    for grp in ['pooled']+[f'year={k}' for k in caps]:
        g=get_rows(ledger,grp)
        m1=g.C1_reviewed;m2=g.C2_reviewed;ibc=g.kind.eq(1)
        recovery.append(dict(scope=grp,n=len(g),ibc=int(ibc.sum()),common_slots=int((m1&m2).sum()),
            both=int((ibc&m1&m2).sum()),C1_only=int((ibc&m1&~m2).sum()),C2_only=int((ibc&~m1&m2).sum()),
            neither=int((ibc&~m1&~m2).sum())))
    return pd.DataFrame(recovery)

def checkdraws(q,dest,caps):
    # Independent sort and explicit all-tie omission instead of the production partition.
    cache=pd.read_csv(dest/'paired.csv')
    gen=np.random.Generator(np.random.PCG64(cfg['bootstrap']['seed']))
    pooled=[]
    trials=cfg['bootstrap']['draws']
    for year,k in caps.items():
        g=q[q.year.eq(year)]
        vectors=np.zeros((trials,5),dtype=np.int32)
        codes=[g[arm].fillna(-np.inf).to_numpy() for arm in ['C1','C2']]
        true=g.kind.to_numpy()==1
        for j in range(0,trials,125):
            draws=gen.integers(0,len(g),size=(125,len(g)))
            vectors[j:j+125,0]=true[draws].sum(axis=1)
            for col,val in enumerate(codes):
                o=np.argsort(-val[draws],axis=1,kind='stable')[:,:k+1]
                ids=np.take_along_axis(draws,o,axis=1)
                take=val[ids[:,:k]]>val[ids[:,k,None]]
                vectors[j:j+125,1+2*col]=take.sum(axis=1)
                vectors[j:j+125,2+2*col]=(true[ids[:,:k]]&take).sum(axis=1)
        pooled.append(vectors)
        checkone(cache,str(year),vectors,len(g))
    checkone(cache,'pooled',sum(pooled),len(q))
    return len(cache)
def checkone(table,scope,stats,n):
    c,k1,j1,k2,j2=stats.astype(float).T
    with np.errstate(invalid='ignore',divide='ignore'):
        def metrics(k,j):return {'tp':j,'reviews':k,'fp':k-j,'recall':j/c,'precision':j/k,'enrichment':j*n/(k*c)}
        a=metrics(k1,j1);b=metrics(k2,j2)
    group=table[table.scope==scope]
    assert len(group)==18
    for r in group.itertuples():
        x=a[r.metric] if r.arm=='C1' else b[r.metric] if r.arm=='C2' else b[r.metric]-a[r.metric]
        x=x[np.isfinite(x)]
        assert len(x)==r.valid
        match([r.lo,r.hi],np.percentile(x,[2.5,97.5]))
def verify_freeze(p,x):
    root=Path('freeze')
    s=d.read(root/'receipt.json')
    assert s['selected']==d.read(Path('choice.json'))['selected']
    d.committed(root/'receipt.json')
    card=d.read(d.pinned(root/'config.json',s['config_sha256']))
    model=joblib.load(d.pinned(root/'candidate.joblib',s['model_sha256']))
    assert card['config_sha256']==d.sha(Path('S_CONFIG.json'))
    assert card['adapter']==d.sha(Path('s_fit.py')) and card['choice']==d.sha(Path('choice.json'))
    a=p.supported
    assert card['supervised_keys']==d.hashlib.sha256('\n'.join(p.index[a]).encode()).hexdigest()
    assert card['training']==a.sum() and card['ibc']==p.kind[a].eq(1).sum()
    assert model['cols']==list(x.columns)==card['features'] and model['seed']==cfg['trial_seed']
    match(model['med'].statistics_,x[a].median().values)
    h=hfeatures(p)
    if s['selected']=='C2':
        assert model['host_cols']==list(h)==card['hosts'] and len(card['hosts'])==7
        match(model['hmed'].statistics_,h[a].median().values)
    assert model['tree'].n_estimators==300 and model['boost'].n_estimators==135
    assert model['linear'].steps[-1][1].C==.04
    return s
def verify_seeds(q,caps,arm,dest):
    sets={}
    st=pd.read_csv(dest/'stability.csv')
    ov=pd.read_csv(dest/'overlap.csv')
    for seed in cfg['stability']:
        f,_=read_arm(arm,seed)
        assert f.index.equals(q.index) and f.score.notna().equals(q.admit&q.supported)
        rows=st[st.seed.eq(seed)]
        for yr,k in caps.items():
            sets[(seed,f'year={yr}')]=set(topids(f.loc[f.year.eq(yr),'score'],k))
        sets[(seed,'pooled')]=set.union(*(sets[(seed,f'year={yr}')] for yr in caps))
        for r in rows.itertuples():
            keys=sets[seed,r.scope]
            assert len(keys)==r.reviews and q.loc[list(keys),'kind'].eq(1).sum()==r.tp
    assert len(ov)==70 and len(st)==35
    for t in ov.itertuples():
        u=sets[t.seed1,t.scope];v=sets[t.seed2,t.scope]
        assert (t.common,t.union)==(len(u&v),len(u|v))
        match([t.jaccard,t.fraction_of_smaller],[len(u&v)/len(u|v),len(u&v)/min(len(u),len(v))])
    return True
def main():
    setup()
    for s in ['S_VERIFICATION.md','s_verify.py','s_metrics.py','s_select.py','s_freeze.py','choice.json','development/receipt.json']:
        d.committed(Path(s))
    dest=Path('development')
    results=d.read(dest/'receipt.json')
    for fn,digest in results['files'].items():d.pinned(dest/fn,digest)
    p,x=frame()
    q=paired(p);caps=capacities(p)
    turn=checkactual(q,dest,caps)
    rec=d.read(Path('choice.json'))
    t=turn.iloc[0]
    assert t.C2_only-t.C1_only==rec['delta']
    assert rec['selected']==('C2' if t.C2_only-t.C1_only>=3 else 'C1')
    print(turn.to_string(index=False),flush=True)
    frozen=verify_freeze(p,x)
    seeds=verify_seeds(q,caps,rec['selected'],dest)
    ncheck=checkdraws(q,dest,caps)
    final=Path('checks');final.mkdir()
    csv(final/'paired_membership.csv',turn)
    data=dict(implementation=d.audit['implementation'],refit=False,locked_science_access=False,
        tested_queues=True,verified_seeds=seeds,bootstrap_intervals=ncheck,draws=cfg['bootstrap']['draws'],
        model=frozen,paired_sha=d.sha(final/'paired_membership.csv'),results_sha=d.sha(dest/'receipt.json'))
    save(final/'receipt.json',data)
    print(data)
if __name__=='__main__':main()
