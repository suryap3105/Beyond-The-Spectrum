"""Check replay of the score, cost and veto paths against saved evaluation tables."""
from precision_metrics import *
from precision_inference import PrecisionCandidate
from precision_data import meta
import precision_policy
from threadpoolctl import threadpool_limits
import json

def verify():
    precision_policy.analyze()
    d=baseline()
    p=cohort().loc[d.index]
    _,c=meta()
    m=PrecisionCandidate()
    f=pd.read_csv(DEST/'decisions_by_parent.csv',index_col='parent',float_precision='round_trip')
    v=pd.read_parquet(DEST/'confirm.parquet').loc[d.index]
    score=v[['current_mild_majority__three3','current_mild_majority__photo5']].min(axis=1)
    free=pd.read_csv(DEST/'pair_all.csv',index_col='parent',float_precision='round_trip').loc[d.index,'free_ratio']
    expanded=(d.old_cut&f.consensus)|((score>1)&(free>2))
    assert len(f)==len(d) and f.index.equals(d.index)
    assert f.reference_at_36.sum()==87 and d.preserve.sum()==65
    keys=[]
    for group in [p.z.notna(),p.catalog.isna(),p.z.isna()&p.catalog.notna(),p.n<14,p.n>=20,p.bands==p.bands.min(),
                  d.preserve,d.old_cut&d.y.eq(0),(f.pool_mild>1)&~d.old_cost,d.old_cut&~f.consensus,
                  (score>1)&(f.pool_mild_sparse_old<=1),(score<=1)&(f.pool_mild_sparse_old>1),
                  expanded&~d.old_cut]:
        keys.extend(p.index[group][:2])
    keys=list(dict.fromkeys(keys))
    checks=['original','screen','pool','pool_mild','pool_full','panel','pool_mild_sparse_old','pool_full_sparse_union']
    info=p.loc[keys,['ext0','ext1','z','catalog']]
    print('Raw checks',len(keys),flush=True)
    for ids in [keys,[keys[0]],list(info.index[info.z.isna()][:1])]:
        v={k:c[k] for k in ids}
        a=m.predict(v,info.loc[ids],d.old_cut.loc[ids])
        expected=f.loc[ids]
        for col in checks:
            np.testing.assert_allclose(a[col],expected[col],rtol=1.e-9,atol=1.e-10,err_msg=col)
        assert a.retained.equals(d.old_cut.loc[ids]&expected.consensus)
        np.testing.assert_allclose(a.ibc_score,score.loc[ids],rtol=1.e-9,atol=1.e-10)
        assert a.ibc_call.equals(score.loc[ids]>1)
        assert a.expanded_queue.equals(expanded.loc[ids])
    s=pd.read_csv(DEST/'rules.csv').query("panel=='base'").set_index('rule')
    for name,row in s.iterrows():
        u=decision(d,f[name]>1)
        for key,value in u.items():
            assert np.isclose(row[key],value),(name,key)
    assert len(pd.read_csv(DEST/'false_positives.csv'))==63
    assert len(pd.read_csv(DEST/'cohort_36.csv'))==36
    checks=dict(replayed=len(keys),parents=len(f),true_positives=int(d.y.sum()),methods=len(s),
                original=decision(d,d.old_cut),pool_mild=decision(d,f.pool_mild>1),
                sparse_fallback=decision(d,f.pool_mild_sparse_old>1),
                confirmed=decision(d,score>1),
                expanded_queue=decision(d,expanded),
                veto=decision(d,d.old_cut&f.consensus),target_met=bool(s.target.any()))
    print(checks,flush=True)
    (DEST/'verified.json').write_text(json.dumps(checks,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify()
