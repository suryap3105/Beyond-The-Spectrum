"""Cross-check only the derived exploratory post hoc inventories. No source-ledger access."""
import csv,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
def read(n):
    d=pd.read_csv(base/'tables'/(n+'.csv'))
    assert d.evidence.eq('Exploratory post hoc').all()
    return d
def check(v):return v in (1,True,'True','1.0')
for file in (base/'tables').glob('*.csv'):
    read(file.stem)
h=read('source_hashes')
assert len(h)==9 and h.git_sha256.equals(h.local_sha256)
for row in h.itertuples():
    assert row.source in (base/'LIMITATIONS.md').read_text(encoding='utf8') if ('blind/physical' in row.source or 'Ibc_screened' in row.source) else True
    assert row.git_sha256 in (base/'LIMITATIONS.md').read_text(encoding='utf8') if ('blind/physical' in row.source or 'Ibc_screened' in row.source) else True
a=read('ibc_parents')
assert a.oid.is_unique and len(a)==146
assert set(read('all_models_missed').oid)==set(a[a.selected_count.eq(0)].oid)
models={'Confirmation':['P0','nested','published'],'G7':['C2','P0','published']}
m=read('missed_ibc')
for co,names in models.items():
    b=a[a.cohort==co]
    for n in names:
        cases=m[(m.arm==n)&(m.cohort==co)]
        assert set(cases.oid)==set(b[~b[n+'_selected'].map(check)].oid)
        assert cases.oid.is_unique
        assert (cases[n+'_gap'].dropna()>0).all()
        for key,x in cases.groupby('distance'):
            assert (x[n+'_gap'].isna()).all() if key in ('not admitted','no eligible score') else (x[n+'_gap'].notna()).all()
assert len(m)==300
assert m.oid.nunique()==120
t=read('taxonomy')
for (c,model),g in t.groupby(['cohort','model']):
    total=g[g.dimension.eq('total')].iloc[0]
    for key,j in g[g.denominator.eq('Ibc in group')].groupby('dimension'):
        assert (j.x.sum(),j.n.sum())==(total.x,total.n)
    for k,j in g[g.denominator.eq('all misses')].groupby('dimension'):
        assert j.x.sum()==total.x
r=read('registry_recall')
for (c,model),g in r.groupby(['cohort','model']):
    rr=g.set_index('exposure')
    assert rr.loc['other_covered','n']==rr.loc['screen_negative','n']+rr.loc['prior_role_or_near','n']
    assert rr.loc['other_covered','x']==rr.loc['screen_negative','x']+rr.loc['prior_role_or_near','x']
    y=g[g.exposure.isin(['other_covered','registry_only','unknown'])]
    assert y.n.sum()==len(a[a.cohort==c])
    assert y.x.sum()==a[a.cohort==c][model+'_selected'].map(check).sum()
pair=read('pairwise_unique')
for i in read('pairwise_inventory').itertuples():
    d=pair[(pair.budget=='primary')&(pair.cohort==i.cohort)&(pair.in_only==i.in_only)&(pair.versus==i.versus)]
    assert d.oid.is_unique and len(d)==i.n and d.oid.isin(a.oid).sum()==i.x
    assert (d[i.in_only+'_reason']=='selected').all() and (d[i.versus+'_reason']!='selected').all()
ci=pd.concat([t,r,read('pairwise_inventory')])[['x','n','lo','hi','rate']]
for x,n,l,u,z in ci.itertuples(index=False,name=None):
    if n==0:assert np.isnan([l,u,z]).all()
    else:
        q=binomtest(x,n).proportion_ci(method='wilson')
        assert np.allclose((q.low,q.high,x/n),(l,u,z),rtol=0,atol=1e-12)
iib=read('iib_objects')
by=read('iib_against_selected')
assert iib[iib.budget=='primary'].oid.nunique()==16 and iib.oid.nunique()==21
assert len(by)==iib.selected_count.sum()*34
assert (by.groupby(['budget','oid','arm','ref']).size()==17).all()
rev=read('review_ranked')
no=read('review_unrankable')
assert rev[rev.first_five].oid.tolist()==read('review_first_five').oid.tolist()
assert rev[rev.first_five].oid.nunique()==85 and rev.oid.nunique()==205
for (co,j,period,reason),d in rev.groupby(['cohort','arm','period','review_reason']):
    assert d.score.is_monotonic_decreasing and d.priority.is_monotonic_increasing
    assert len(d[d.first_five])==5
    assert d.gap.gt(0).all() if reason=='Ibc just below' else d.gap.le(0).all()
assert set(zip(m.oid,m.arm))==set(zip(no.oid,no.arm))|set((x.oid,x.arm) for x in rev.itertuples() if x.review_reason=='Ibc just below')
assert set(iib[iib.budget=='primary'].oid)==set(rev[rev.label=='SN IIb'].oid)
print(f'Exploratory post hoc accounting passed. {len(ci)} Wilson rows including empty strata, {len(m)} Ibc misses by arm, {len(by)} IIb comparison rows, {len(pair)} directional differences across all budgets.')
