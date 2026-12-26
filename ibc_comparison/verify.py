"""Offline cross-checks of reported scores and diagnostics, using saved predictions only."""
from pathlib import Path
import json,hashlib
from controls import correct
from uncertainty import OUT,OA,paired,threadpool_limits
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss
from scipy.stats import binomtest
from importlib.metadata import version

def read(name):
    return pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')


def check(y,p,ref):
    np.testing.assert_allclose([average_precision_score(y,p),brier_score_loss(y,p),log_loss(y,p)],
                               [ref.AP,ref.Brier,ref.logloss],rtol=0,atol=1e-10)


def run():
    record={}
    matched=[]
    subgroups=[]
    targets=[]
    base=read('routing')
    p=pd.read_csv(OA/'results/parents.csv')
    assert p.parent.is_unique and len(p)==5093
    evidence=pd.read_csv(OA/'results/evidence.csv',index_col='parent')
    for survey,expected in [('ATLAS',650),('ZTF',2764)]:
        d=read(survey+'_queue').set_index('parent')
        assert set(d.index)==set(p[(p.survey==survey)&(p.status=='later')].parent)
        assert d.index.is_unique and len(d)==expected
        r=base[base.survey==survey].set_index('arm')
        for arm in ['base','d30','no_z','routed','thin','thin_routed','thin_no_z','flat','thin_flat']:
            check(d.y,d[arm],r.loc[arm])
            assert d.groupby('year')[arm].rank(method='max',ascending=False).equals(d[arm+'_rank'])
            assert d.loc[d[arm+'_rank']<=10,'y'].sum()==r.loc[arm,'hits']
            a=d.groupby(arm).y.agg(['sum','size']).sort_index(ascending=False).cumsum()
            a['fp']=a['size']-a['sum']
            a['precision']=a['sum']/a['size']
            target=int(np.ceil(.6*d.y.sum()))
            cut=a[a['sum']>=target].iloc[0]
            n2=a.loc[a.fp<=(len(d)-d.y.sum())*.02,'sum'].max()
            assert np.isclose(n2/d.y.sum(),r.loc[arm,'R02'])
            new=d[arm+'_rank'].le(10)
            old=d.base_rank.le(10)
            added=int(d.y@(new&~old))
            lost=int(d.y@(old&~new))
            targets.append(dict(survey=survey,arm=arm,target=target,false_at_60=int(cut.fp),
                                precision_at_60=cut.precision,true_at_2pct=int(n2),added=added,lost=lost,
                                fixed_queue_exact_p=binomtest(added,added+lost).pvalue if added+lost else 1.))
        for rule in ['decision_0','decision_0.5','decision_1']:
            assert np.isclose(f1_score(d.family,d[rule],average='macro'),r.loc[rule,'macro'])
        for name,g in [('all',d),('no_conflicts',d[~evidence.loc[d.index,'cross_boundary']]),
                       ('sparse_by_day30',d[d.n30<14]),('dense_by_day30',d[d.n30>=14])]:
            for arm in ['base','d30','no_z','routed','flat']:
                top=g.groupby('year')[arm].rank(method='max',ascending=False)<=10
                kept=g[arm+'_rank']<=10
                bins=np.floor(10*g[arm]).clip(upper=9)
                subgroups.append(dict(survey=survey,group=name,arm=arm,n=len(g),ibc=g.y.sum(),
                            ap=average_precision_score(g.y,g[arm]),brier=brier_score_loss(g.y,g[arm]),
                            ece=(g[arm]-g.y).groupby(bins).sum().abs().sum()/len(g),
                            mean_score=g[arm].mean(),in_original_queue=int(g.y@kept),reranked=int(g.y@top)))
        gained=d[(d.y==1)&(d.change=='added')]
        lost=d[(d.y==1)&(d.change=='lost')]
        record[survey]=dict(parents=len(d),positive=int(d.y.sum()),gained=len(gained),lost=len(lost),
                            fixed_queue_exact_p=binomtest(len(gained),len(gained)+len(lost)).pvalue)
        matched+=paired(d,d.year.values,survey,'base',['flat','routed'])
        matched+=paired(d,d.year.values,survey,'routed',['flat'])
        if survey=='ZTF':
            for z in (False,True):
                q=d.join(correct(z),on='oid',how='inner',validate='1:1')
                assert (q.y==q.Label.eq(4)).all()
                for ref in ('pSNIbc','prior_corrected'):
                    matched+=paired(q,q.year.values,'ztf_overlap_'+str(z),ref,['routed' if z else 'no_z'])
    for name in ['chronological','folds_noz','folds_z']:
        d=read(name)
        assert d.parent.is_unique and d.oid.is_unique
        for row in read('phase_metrics').query('panel==@name').itertuples():
            check(d.y,d[row.arm],row)
    d=read('binary_identified')
    assert d.oid.is_unique and d.year.between(2021,2023).all() and d.y.sum()==83
    for row in read('binary').itertuples():
        check(d.y,d[row.case+'_'+row.arm],row)
    np.testing.assert_allclose(d.spec_AugJoint/2+d.spec_AugShape/2,d.spec_OANet_binary)
    for row in read('binary_checks').query("panel=='all' and arm=='blend_cal'").itertuples():
        check(d.y,d[row.case+'_'+row.arm],row)
    for row in read('historical_sources').itertuples():
        assert hashlib.sha256((OUT.parent/row.source).read_bytes()).hexdigest()==row.sha256
    record['historical_tables']=len(read('historical_sources'))
    record['historical_rows']=int(read('historical_sources').rows.sum())
    record['versions']={k:version(k) for k in ('numpy','pandas','scikit-learn','lightgbm','scipy','joblib')}
    pd.DataFrame(subgroups).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(targets).to_csv(OUT/'target_cost.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'matched_intervals.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(record,indent=2))
    print(record)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
