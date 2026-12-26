from pathlib import Path
import csv,json,math
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import d1 as d
import effects as e
for f in ('check.py','CHECKS.md','effects.py','run.py'):d.committed(Path(f))
o=Path('results')
rec=d.read(o/'receipt.json')
assert rec['registration']==d.reg and rec['config']==d.sha(d.cfg)
for k,h in rec['outputs'].items():assert d.sha(o/k)==h
def ci(t,n,a=.95):
    return tuple(binomtest(int(t),int(n)).proportion_ci(a,method='wilson'))
def near(a,b):assert np.allclose(a,b,rtol=1e-10,atol=1e-12),[a,b]
def table(k):return pd.read_csv(o/(k+'.csv'),keep_default_na=False)
for f in ['counts','sealed_design_rates']:
    for r in table(f).itertuples():
        if r.n:
            near(ci(r.x,r.n),[r.lo,r.hi])
            near(r.fraction,r.x/r.n)
m=table('boundary')
z=table('contamination')
assert len(set(m.parent)|set(z.parent))==106
assert (m.gap==m.worst-m.K).all() and (m.gap>=1).all() and (m.margin_shortfall>0).all()
assert list(pd.cut(m.gap,[0,25,50,100,math.inf],labels=False).value_counts().sort_index())==[18,13,22,20]
for row in table('lost_cross').itertuples():
    a=m[(m.year==row.year)&(m.source==row.source)&(m.bin==row.bin)&(m.label==row.label)&(m['sparse']==row.sparse)]
    assert len(a)==row.lost
    near(ci(len(a),len(m)),[row.lo,row.hi])
assert z.label.str.startswith('SN Ia').sum()==19 and (z.worst<=z.K).all()
fx=table('effects')
assert len(fx)==600 and not fx.duplicated(['first','second','conditional_on','feature']).any()
for row in fx.itertuples():
    assert (row.a_missing_n,row.b_missing_n) in [(73,33),(19,29),(19,73)]
    assert row.n_a<=row.a_finite and row.n_b<=row.b_finite
    for side in ['a','b']:
        a=lambda s:getattr(row,side+'_'+s)
        near(ci(a('missing_x'),a('missing_n')),[a('missing_lo'),a('missing_hi')])
        assert a('median_valid')==20000 and a('min')<=a('median_lo')<=a('median_hi')<=a('max')
    assert row.effect_valid==20000 and -1<=row.effect_lo<=row.effect_hi<=1
    if row.feature=='P0' and row.second!='hit':assert row.effect==(-1 if row.first=='lost' else 1)
    if row.feature=='n' and row.first=='lost':near([row.a_median,row.b_median],[m.n.median(),z.n.median()])
# Direct equal-weight vote enumeration with a tie and one missing value
a=pd.DataFrame({'v':[1,4,4,np.nan]})
b=pd.DataFrame({'v':[1,3,5]})
def toys(u):
    return (u,np.ones((5,len(u))),{0:np.arange(len(u))})
truth=[np.sign(s-t) for s in a.v.dropna() for t in b.v]
near(e.effect(toys(a),toys(b),'v')['effect'],np.mean(truth))
near(e.stats(a,np.ones((5,len(a))),'v','a_')[1],np.full(5,4.))
p=table('power')
for row in p.itertuples():
    k=row.K
    top=ci(row.locked_ibc,row.locked_total,.975)[1]
    assert k==29 and k==round(row.locked_total*62/2029)
    passes=[i for i in range(k+1) if ci(i,k,.975)[0]/top>row.goal]
    assert min(passes)==row.needed
    for prob,expected in [(row.precision,row.probability),(row.prec_lo,row.sensitivity_lo),(row.prec_hi,row.sensitivity_hi)]:
        near(sum(math.comb(k,i)*prob**i*(1-prob)**(k-i) for i in passes),expected)
    near([ci(row.needed-1,k,.975)[0]/top,ci(row.needed,k,.975)[0]/top],[row.previous_lower,row.passing_lower])
assert not Path('verification.json').exists()
def missing(g,other,side):
    a=fx[(fx['first']==g)&(fx.second==other)&(fx.conditional_on=='year')&fx.feature.isin(['arn_bias0','arn_bias1'])]
    assert len(a)==2
    return int(a[side+'_missing_x'].sum())
# Every supported event has at least one band. The two absent-band flags are disjoint.
facts=[('single_band_lost',missing('lost','control','a'),73),('single_band_selected_controls',missing('lost','control','b'),33),
    ('single_band_selected_ibc',missing('sel_ia','hit','b'),29),
    ('original_outer_positive',242,5664),('combined_90',5,242),('combined_60',26,242),
    ('combined_90_fp',5,5422),('combined_60_fp',26,5422),('physical_90',8,242),('physical_90_fp',2,5422),
    ('physical_admit',224,242),('combined_admit',234,242),('physical_control',1477,5422),('combined_control',3656,5422),
    ('physical_sparse',87,99),('combined_sparse',94,99),('outer_no_fit',152,5664),('outer_no_fit_ibc',6,242),
    ('2024_sparse',586,1298),('2024_insufficient',81,1298),('2021_23_insufficient',1,2764),
    ('historical_2020_positive',0,25),('historic_lost_admitted_supported',11,11),('verification_flux',17,818),
    ('control_count',919,956),('matched_reference_supervised',893,924),('2021_23_redshift',0,2764),
    ('protocol_slot_share',29,956),('confirmed_slot_share',62,2029),
    ('confirmed_Ia_per_review',19,62),('confirmed_IIb_per_review',6,62),('confirmed_II_per_review',8,62),
    ('no_repeat_direct_id',0,2029),('previous_ambiguous',28,2900)]
rows=[]
for k,x,n in facts:
    l,h=ci(x,n)
    rows.append(dict(what=k,x=x,n=n,fraction=x/n,lo=l,hi=h))
pd.DataFrame(rows).to_csv('ledger_intervals.csv',index=False,lineterminator='\n')
checks=dict(implementation=d.git('.','rev-parse','HEAD').decode().strip(),summary_receipt=d.sha(o/'receipt.json'),
    intervals=d.sha(Path('ledger_intervals.csv')),n_effects=len(fx),n_design_rows=len(p),
    diagnostics_checked=True,new_scoring=False,new_physical_queries=False)
Path('verification.json').write_bytes((json.dumps(checks,indent=2)+'\n').encode())
print(checks)
