"""Invariants and paired differences for the chosen day-90 policies."""
from precision_metrics import *
from uncertainty import paired
from threadpoolctl import threadpool_limits
import joblib

def check():
    p=cohort()
    d=baseline()
    tr=p[p.status.eq('train')]
    a=pd.read_csv(DEST/'final_by_parent.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    assert a.index.is_unique and np.array_equal(a.new_call,a.new_ratio>1)
    assert a.loc[d.preserve,'expanded_queue'].all() and a.loc[d.preserve,'veto_keep'].all()
    assert a.loc[(a.early_cost|d.old_cost)&d.y.eq(1),'new_call'].all()
    assert set(pd.read_csv(DEST/'final_36.csv').parent)<=set(pd.read_csv(DEST/'final_63.csv').parent)
    assert (tr.start+90).max()<p.loc[d.index].start.min()
    for tag in ['screen','late']:
        feat,cfg=joblib.load(DEST/(tag+'.joblib'))
        o=pd.read_csv(DEST/(tag+'_oof.csv'),index_col='parent',float_precision='round_trip').loc[tr.index]
        assert set(o.index).isdisjoint(d.index)
        v=cost_ratio(o[['Ia','II','Ibc']].values,feat.prior)
        for key,n in [('low_fp',20),('mid_fp',49)]:
            limit=int(np.floor(n*(1-tr.y).sum()/(len(d)*(1-feat.prior[2]))))
            cut=np.sort(v[tr.y==0])[::-1][limit]
            np.testing.assert_allclose(cut,cfg[key])
        np.testing.assert_allclose(v[tr.y==1].min(),cfg['floor'])
    # Use a monotone transform into (0,1) solely for the AP implementation.
    # The generic routine also returns calibration metrics, which are discarded here.
    d['rank_score']=a.new_ratio/(1+a.new_ratio)
    r=paired(d,d.year.values,'historical_ZTF','final',['rank_score'])
    r=pd.DataFrame(r).query("metric=='AP'")
    r.to_csv(DEST/'rank_interval.csv',index=False)
    print(r.round(5).to_string(index=False))
    rows=[]
    for yr in sorted(d.year.unique()):
        m=d.year==yr
        for arm in ['old_cut','veto_keep','expanded_queue','old_cost','early_cost','new_call']:
            rows.append(dict(year=yr,arm=arm,**decision(d.loc[m],a.loc[m,arm])))
    t=pd.DataFrame(rows)
    t.to_csv(DEST/'year_comparison.csv',index=False)
    print(t[['year','arm','tp','fp','retained','IIb']].to_string(index=False))
    print('All checks passed',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
