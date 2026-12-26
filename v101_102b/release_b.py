"""Final eligibility, exclusion, acquisition and paired diagnostics without modifying prior releases."""
from measure_b import *
def export():
    a=df(R/'admission.csv');h=df(R/'sparse.csv');b=h[~h.delayed]
    b.to_csv(R/'primary.csv');b[b.role.eq('train')].to_csv(R/'primary_training.csv')
    h[h.delayed].to_csv(R/'delayed.csv')
    # All previous metadata screens and raw counterparts go forward as potential conflicts.
    rows=[]
    for name in ['census.csv.gz','additional_screen.csv','counterparts.csv','more/counterparts.csv']:
        x=df(R/name)
        for oid,u in x.iterrows():
            keys=B.aliases(oid,re.sub(r'\s{2,}','|',str(u.get('alias_list',''))))
            rows.append(dict(identity=oid,aliases='|'.join(sorted(keys)),ra=u.ra,dec=u.dec,source=name,V11_eligible=False))
    ex=pd.DataFrame(rows)
    ex.to_csv(R/'screen_exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    assert B.veto(a,ex).all()
    match=pd.concat([df(R/'matches.csv'),df(R/'more/matches.csv')])
    assert match.index.is_unique
    m=match[['cohort','draw','decision','match','oid','sep','second']].copy()
    m['result']=np.where(m.match.eq('fetch'),m.oid.map(a.status),m.match)
    assert not m.result.isna().any()
    m.to_csv(R/'disposition.csv')
    u=m[m.draw].copy();assert len(u)==240
    u['probability']=240/df(R/'census.csv.gz').blind_frame.sum()
    for col in ['field','year','first_band','first_mag','base_both','full_both','full_pairs','full_repeat','usable','historical_evidence','sparse']:
        u[col]=u.oid.map(a[col]).where(u.match.eq('fetch'))
    u['season']=u.oid.map(a.trigger).where(u.match.eq('fetch')).map(lambda x:str(pd.to_datetime(x,origin='1858-11-17',unit='D').quarter) if np.isfinite(x) else 'unknown')
    u['brightness']=pd.cut(u.first_mag,[0,17,18,19,20,50],include_lowest=True).astype(str)
    u.to_csv(R/'blind_sample.csv')
    report=[]
    for cat in ['field','season','first_band','brightness','cohort']:
        for val,f in u.groupby(cat,dropna=False):
            report.append(dict(by=cat,value=val,n=len(f),retrieved=f.match.eq('fetch').sum(),retained=f.result.isin(['sparse','well']).sum(),
             sparse=f.result.eq('sparse').sum(),unconfirmed=f.result.eq('unconfirmed').sum(),measured_repeat=f.full_repeat.eq(True).sum()))
    pd.DataFrame(report).to_csv(R/'blind_breakdown.csv',index=False)
    rows=[]
    for group,z in [('primary',b),('delayed',h[h.delayed]),('all',h)]:
        for name,t in [('all',z),*list(z.groupby('truth'))]:
            for role,q in [('all',t),*list(t.groupby('role'))]:
                rows.append(dict(group=group,truth=name,role=role,n=len(q),spectra=q.spec_id.count(),fields=q.field.count(),
                    base_both=q.base_both.sum(),both=q.full_both.sum(),original_pair=q.base_pairs.gt(0).sum(),pair=q.full_pairs.gt(0).sum(),
                    original_repeat=q.base_repeat.sum(),repeated=q.full_repeat.sum(),n0=q.base_pairs.sum(),n1=q.full_pairs.sum(),
                    forced=q.extra.sum(),changed=q.extra.gt(0).sum(),points=q.full_n.sum()))
    counts=pd.DataFrame(rows);counts.to_csv(R/'coverage.csv',index=False)
    print(counts.query("truth in ['all','Ibc'] and role=='all'").to_string(index=False),flush=True)
    v=U.read(R/'frozen_new.npz');assert np.array_equal(v['ids'],h.index)
    t=h.truth.map(B.codes).to_numpy(int);paired=[]
    for pol in POLS:
        for group,j in [('primary',~h.delayed),('delayed',h.delayed),('all',h.role.notna()),('primary_repeat',~h.delayed&h.full_repeat)]:
            paired+=U.H.draws(t,v,j.to_numpy(),group,[pol+'__base',pol+'__full'],False)
    pd.DataFrame(paired).to_csv(R/'transfer_new_paired.csv',index=False)
    # All enrolled recall, not conditioned on which policy was able to classify.
    p=U.read(R/'schedule_calls.npz');w=U.read(R/'reserve.npz')
    old=df(AR/'information.csv')
    assert np.array_equal(old.index,p['ids']) and np.array_equal(old.index,w['ids'])
    t=old.truth.map(B.codes).to_numpy(int)
    rng=np.random.default_rng(102204);out=[]
    for pol in POLS:
        d={key:p[pol+'__'+key][:,3]==2 for key in MODES}
        d['reserve']=w[pol+'__reserve'][:,3]==2
        for a1,b1 in [('ordinary','reserve'),('ordinary','repeat'),('single','repeat'),('one','repeat')]:
            delta=d[b1].astype(int)-d[a1].astype(int)
            for metric,j in [('recall',t==2),('FPR',t!=2)]:
                z=delta[j];q=rng.choice(z,size=(10000,len(z))).mean(1);lo,hi=np.quantile(q,[.025,.975])
                out.append(dict(policy=pol,reference=a1,arm=b1,metric=metric,delta=z.mean(),lower=lo,upper=hi,added=sum(z==1),lost=sum(z==-1)))
    pd.DataFrame(out).to_csv(R/'operating_changes.csv',index=False)
    print('Exclusions',len(ex),u.result.value_counts().to_dict(),flush=True)
if __name__=='__main__':export()
