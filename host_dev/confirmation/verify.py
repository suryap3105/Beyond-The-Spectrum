"""Reconstruct actual queues and estimands from immutable ledgers without scoring or changing cutoffs."""
from confirmation.clear import *
from scipy.stats import binomtest
def main():
    register()
    for f in ['identity','forecast','prefix','scores_P0','posterior','scores_svi','scores_nested','lock','outcomes','results']:verify(C/f)
    m=pd.read_csv(C/'identity/eligible.csv')
    a=pd.read_parquet(C/'lock/scores.parquet')
    t=pd.read_csv(C/'outcomes/labels.csv')
    assert m.parent.equals(t.parent) and t.parent.equals(a.parent) and m.oid.equals(t.oid)
    counts=pd.read_csv(C/'identity/clearance.csv')
    assert np.array_equal(a.groupby('year').size(),counts.eligible)
    frames=pd.read_csv(C/'results/queues.csv')
    members=pd.read_csv(C/'results/members.csv')
    arms=read(C/'lock/receipt.json')['arms']
    n=0
    for yr,u in a.groupby('year'):
        joint=u.dropna(subset=['P0','SP'])
        h3=joint[['P0','SP']].rank(pct=True).mean(axis=1)
        np.testing.assert_allclose(h3,joint.H3)
        assert u.H3.notna().sum()==len(h3)
        for k in [10,25,50]:
            lim=k if yr!=2026 else k//2
            for arm in arms:
                rank=u.loc[u.admit&u[arm].notna()].sort_values(arm,ascending=False)
                want=[]
                for _,group in rank.groupby(arm,sort=False):
                    if len(want)+len(group)>lim:break
                    want.extend(group.idx)
                sel=members[(members.year==yr)&(members.arm==arm)&(members.k==k)]
                assert len(sel)==len(want) and set(sel.idx)==set(want)
                n+=1
    pool=frames[frames.scope.eq('pooled')]
    for r in pool.itertuples():
        x=members[(members.k==r.k)&(members.arm==r.arm)]
        assert r.tp==x.kind.eq(1).sum() and r.fp==x.kind.ne(1).sum()
        assert len(x)==r.reviews and x.idx.is_unique
        assert r.ibc==t.kind.eq(1).sum() and r.n==len(a)
        np.testing.assert_allclose(r.enrichment,r.tp*r.n/(r.ibc*len(x)))
        pieces=frames[(frames.k==r.k)&(frames.arm==r.arm)&frames.scope.isin(['2024','2025','2026'])]
        for term in ['n','ibc','reviews','tp','fp','IIb','peculiar_Ia','other_Ia','other_II']:
            assert getattr(r,term)==pieces[term].sum()
    pairs=pd.read_csv(C/'results/paired.csv')
    index=frames.set_index(['scope','k','arm'])
    for r in pairs.itertuples():
        left=index.loc[r.scope,r.k,r.arm];right=index.loc[r.scope,r.k,r.ref]
        assert r.tp==left.tp-right.tp
        np.testing.assert_allclose(r.enrichment,left.enrichment-right.enrichment,atol=1e-10,equal_nan=True)
    p=pool[(pool.arm=='P0')&(pool.k==25)].iloc[0]
    ci=lambda x,n:binomtest(int(x),int(n)).proportion_ci(.975,method='wilson')
    low=ci(p.tp,p.reviews).low/ci(p.ibc,p.n).high
    high=ci(p.tp,p.reviews).high/ci(p.ibc,p.n).low
    np.testing.assert_allclose([low,high],[p.enrichment_lo,p.enrichment_hi])
    assert bool(low>5 and t.kind.ge(0).all())==read(C/'results/testing.json')['a']['passed']
    counts=dict(seasonal_queues=n,pooled_rows=len(pool),contrast_rows=len(pairs),independent_Wilson=[low,high],no_rescore=True,
        registration='68a4d7f',config_sha256=digest(C/'CONFIG.json'))
    if (C/'checks.json').exists():
        recorded=read(C/'checks.json')
        assert all(recorded[k]==v for k,v in counts.items())
    else:save(C/'checks.json',dict(**counts,git=git('rev-parse','HEAD').decode().strip()))
    print(read(C/'checks.json'))
if __name__=='__main__':main()
