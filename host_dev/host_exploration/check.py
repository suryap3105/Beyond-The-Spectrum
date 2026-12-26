"""Independent read-only verification of the host extension."""
from host_exploration.queues import *
from scipy.stats import binomtest
from base import save
def run():
    cfg,q,f=check_features()
    verify(C/'scores_hosts');verify(E/'lock');verify(E/'results')
    assert git('diff','--name-only',cfg['baseline'],'--','confirmation/lock','confirmation/results','confirmation/outcomes','host_scores').strip()==b''
    ranks=pd.read_parquet(E/'lock/scores.parquet')
    t=pd.read_csv(C/'outcomes/labels.csv')
    z=pd.read_csv(E/'results/members.csv')
    m=pd.read_csv(E/'results/metrics.csv')
    old=pd.read_csv(C/'lock/queues.csv')
    changes=pd.read_csv(E/'results/changes.csv')
    paired=pd.read_csv(E/'results/paired.csv')
    assert q.parent.equals(t.parent)
    checks=0
    for y in YRS:
        for k,cap in capacities(y).items():
            for arm in cfg['arms']:
                a=ranks.loc[q.year.eq(y),arm].dropna().sort_values(ascending=False)
                desired=[]
                for score,level in a.groupby(a,sort=False):
                    if len(desired)+len(level)>cap:break
                    desired.extend(level.index)
                v=z[(z.k==k)&(z.year==y)&(z.arm==arm)]
                assert len(set(desired))==len(v) and set(v.idx)==set(desired)
                assert t.loc[v.idx,'parent'].tolist()==v.parent.tolist()
                assert q.admit[desired].all() and q.support[desired].all()
                checks+=1
    yes=set(t.idx[t.kind==1])
    for k in K:
        p=set(old.idx[(old.k==k)&(old.arm=='P0')])
        for arm in cfg['arms']:
            ids=set(z.idx[(z.k==k)&(z.arm==arm)])
            row=m[(m.scope=='pooled')&(m.k==k)&(m.arm==arm)].iloc[0]
            assert len(ids&yes)==row.tp and len(ids)==row.reviews and len(ids-yes)==row.fp
            bounds=binomtest(len(ids&yes),len(ids)).proportion_ci(.975,method='wilson')
            denom=binomtest(len(yes),len(q)).proportion_ci(.975,method='wilson')
            np.testing.assert_allclose([row.enrichment_lo,row.enrichment_hi],[bounds.low/denom.high,bounds.high/denom.low])
            w=changes[(changes.scope=='pooled')&(changes.arm==arm)&(changes.k==k)].iloc[0]
            assert len(ids&p)==w.shared and len((ids-p)&yes)==w.added and len((p-ids)&yes)==w.lost
            for split in [['hosted','unassociated'],['sparse','non_sparse'],['distance','no_distance'],['2024','2025','2026']]:
                part=m[(m.arm==arm)&(m.k==k)&m.scope.isin(split)]
                for name in ['n','ibc','tp','fp','reviews','Ia','IIb','peculiar_Ia','other_II']:assert part[name].sum()==row[name]
    tab=m.set_index(['scope','k','arm'])
    for r in paired.itertuples():
        a=tab.loc[r.scope,r.k,r.arm];b=tab.loc[r.scope,r.k,r.ref]
        assert r.tp==a.tp-b.tp
        np.testing.assert_allclose(r.enrichment,a.enrichment-b.enrichment,atol=1e-10,equal_nan=True)
    for a,h in verify(C/'scores_hosts')['models'].items():pinned(D/'host_scores'/f'{a}_82037.joblib',h)
    assert verify(C/'lock')['arms']==['P0','SP','SPcuts','nested','published','combined','H3']
    receipt=dict(previous_tree=cfg['baseline'],registration=REV,sha256=CFG,host_queues_verified=checks,paired_differences=len(paired),
          earlier_metric_rows_checked=read(E/'results/receipt.json')['prior_metric_rows_verified'],n=len(q),hosted=int(f.associated.sum()),
          prior_membership_hash=digest(C/'lock/memberships.npz'),old_files_changed=0,pre_event_releases=bool(f.timely.all()),
          imaging_overlap=int(f.ps1_overlap.sum()),G7_and_V11_access=False)
    if (E/'checks.json').exists():assert read(E/'checks.json')==receipt
    else:save(E/'checks.json',receipt)
    print(receipt)
if __name__=='__main__':run()
