"""Retrospective development summaries and paired within-season parent bootstrap."""
from s_select import *
import itertools
def interval(x,n):
    lo,hi=d.wil(int(x),int(n))
    return dict(x=int(x),n=int(n),rate=x/n if n else np.nan,lo=lo,hi=hi)
def summary(q,m,arm,scope):
    f=q.kind.eq(1)
    b=int(f.sum())
    k=int(m.sum())
    n=len(q)
    j=int((m&f).sum())
    p=interval(j,k)
    r=interval(j,b)
    base=interval(b,n)
    ell,eu=d.band(j,k,b,n) if k and b else (np.nan,np.nan)
    return dict(arm=arm,scope=scope,n=n,ibc=b,reviews=k,tp=j,fp=k-j,
        **{t+l:o[key] for t,o in [('precision',p),('recall',r),('prevalence',base)] for key,l in [('rate',''),('lo','_lo'),('hi','_hi')]},
        enrichment=p['rate']/base['rate'] if b else np.nan,enrichment_lo=ell,enrichment_hi=eu)
def frames(q):
    yield 'pooled',q
    for col in ['year','pipeline','sparse','bands']:
        for val,g in q.groupby(col):yield f'{col}={val}',g
def resample(q,cap):
    gen=np.random.default_rng(cfg['bootstrap']['seed'])
    n=cfg['bootstrap']['draws']
    store=[]
    arms=cfg['arm_order']
    for year,k in cap.items():
        g=q[q.year==year]
        flag=g.kind.eq(1).to_numpy()
        y=np.zeros((n,5),dtype=int)
        fields=[g[a].fillna(-np.inf).to_numpy() for a in arms]
        for i in range(0,n,125):
            b=slice(i,min(n,i+125))
            ids=gen.integers(len(g),size=(len(y[b]),len(g)))
            target=flag[ids]
            y[b,0]=target.sum(axis=1)
            for j,v in enumerate(fields):
                score=v[ids]
                boundary=np.partition(score,len(g)-k-1,axis=1)[:,len(g)-k-1]
                mask=score>boundary[:,None]
                y[b,1+2*j]=mask.sum(axis=1)
                y[b,2+2*j]=(mask&target).sum(axis=1)
        store.append((str(year),y,len(g)))
    store.append(('pooled',sum(v[1] for v in store),len(q)))
    out=[]
    for name,y,N in store:
        b,k1,t1,k2,t2=y.astype(float).T
        with np.errstate(invalid='ignore',divide='ignore'):
            def rate(t,k):
                return dict(tp=t,reviews=k,fp=k-t,precision=t/k,recall=t/b,enrichment=(t/k)/(b/N))
            a,c=rate(t1,k1),rate(t2,k2)
        for key in a:
            for label,v in [('C1',a[key]),('C2',c[key]),('C2-C1',c[key]-a[key])]:
                ok=v[np.isfinite(v)]
                lo,hi=np.quantile(ok,cfg['bootstrap']['tails']) if len(ok) else (np.nan,np.nan)
                out.append(dict(scope=name,n=N,arm=label,metric=key,lo=lo,hi=hi,draws=n,valid=len(ok)))
    return pd.DataFrame(out)
def main():
    setup()
    for fn in ['s_select.py','s_metrics.py','choice.json','freeze/receipt.json']:d.committed(Path(fn))
    root=Path('development')
    assert not root.exists()
    p,_=frame()
    q=paired(p)
    caps=capacities(p)
    rec=d.read(Path('choice.json'))
    selected=rec['selected']
    armstats=[];contamination=[];loss=[];individual=[];seedresults=[];overlap=[]
    names={0:'other_Ia',2:'IIb',3:'peculiar_Ia',4:'other_II'}
    q['cap']=q.year.map(caps)
    for arm in cfg['arm_order']:
        chosen=members(q,caps,q[arm])
        assert int((chosen&q.kind.eq(1)).sum())==rec['totals'][arm]['found']
        q[arm+'_reviewed']=chosen
        best=q.groupby('year')[arm].rank(method='min',ascending=False)
        worst=q.groupby('year')[arm].rank(method='max',ascending=False)
        assert worst.le(q.cap).equals(chosen)
        gap=worst-q.cap
        hit=q.kind.eq(1)
        crosses=(best<=q.cap)&(worst>q.cap)
        group=np.select([chosen,~q.admit,~q.supported,crosses,gap.le(25),gap.le(50),gap.le(100)],
            ['reviewed','gate','fit','straddling_tie','1-25','26-50','51-100'],default='101+')
        for idx in q.index[hit&~chosen]:
            i=q.index.get_loc(idx)
            individual.append(dict(parent=idx,arm=arm,year=q.year.at[idx],sparse=q['sparse'].at[idx],
                    bands=q.bands.at[idx],capacity=q.cap.at[idx],best=best.at[idx],worst=worst.at[idx],
                    distance=gap.at[idx],reason=group[i]))
        group=pd.Series(group,index=q.index)
        for tag,g in frames(q):
            m=chosen.loc[g.index]
            armstats.append(summary(g,m,arm,tag))
            f=g.kind.eq(1)
            for k,v in names.items():
                count=int((m&g.kind.eq(k)).sum())
                for denom,n in [('controls_only',int((m&~f).sum())),('all_reviews',int(m.sum()))]:
                    contamination.append(dict(arm=arm,scope=tag,denominator=denom,subtype=v,**interval(count,n)))
            for k in ['gate','fit','straddling_tie','1-25','26-50','51-100','101+']:
                for denom,mask in [('all_missed',f&~m),('supported_missed',f&~m&g.supported&g.admit)]:
                    if denom=='supported_missed' and k in ['gate','fit']:continue
                    loss.append(dict(arm=arm,scope=tag,reason=k,denominator=denom,
                                **interval((mask&group.loc[g.index].eq(k)).sum(),mask.sum())))
    table=pd.DataFrame(armstats)
    bs=resample(q,caps)
    def point(row):
        scope=row.scope if row.scope=='pooled' else 'year='+row.scope
        z=table[table.scope.eq(scope)].set_index('arm')
        return z.loc['C2',row.metric]-z.loc['C1',row.metric] if row.arm=='C2-C1' else z.loc[row.arm,row.metric]
    bs['point']=bs.apply(point,axis=1)
    sets={}
    for seed in cfg['stability']:
        v,_=read_arm(selected,seed)
        assert v.index.equals(q.index)
        m=members(q,caps,v.score)
        for tag,g in list(frames(q))[:7]:
            keep=m.loc[g.index]
            sets[seed,tag]=set(g.index[keep])
            seedresults.append(dict(seed=seed,**summary(g,keep,selected,tag)))
    for a,b in itertools.combinations(cfg['stability'],2):
        for tag,g in list(frames(q))[:7]:
            x,y=sets[a,tag],sets[b,tag]
            j=len(x&y)
            overlap.append(dict(seed1=a,seed2=b,scope=tag,n_parents=len(g),reviews1=len(x),reviews2=len(y),
                    common=j,union=len(x|y),jaccard=j/len(x|y),fraction_of_smaller=j/min(len(x),len(y))))
    root.mkdir()
    for name,data in [('summary',table),('paired',bs),('contamination',contamination),('losses',loss),
                     ('missed_ibc',individual),('stability',seedresults),('overlap',overlap)]:
        csv(root/(name+'.csv'),pd.DataFrame(data))
    q[['year','cap','kind','supported','admit','sparse','bands','C1','C2','C1_reviewed','C2_reviewed']].to_parquet(root/'ledger.parquet')
    save(root/'receipt.json',dict(reg=REG,implementation=d.audit['implementation'],choice=d.sha(Path('choice.json')),
           files={p.name:d.sha(p) for p in root.iterdir()}))
    print(table[table.scope.eq('pooled')].to_string(index=False))
    print(bs[(bs.scope=='pooled')&(bs.arm=='C2-C1')].to_string(index=False))
if __name__=='__main__':main()
