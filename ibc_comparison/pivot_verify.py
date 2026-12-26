"""Check coverage, fixed workload, forecasts, rank counts, class heads and history."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,log_loss,brier_score_loss,roc_auc_score
from candidate import CACHE,allocate,CL
from common import OUT,OA
from scipy.stats import binomtest
import json,hashlib


def read(name):
    return pd.read_csv(CACHE/(name+'.csv'),float_precision='round_trip')


def verify(d,p,r):
    assert len(p)==r.N and d.y.sum()==r.positives and d.y.isin([0,1]).all()
    np.testing.assert_allclose([average_precision_score(d.y,p),brier_score_loss(d.y,p),log_loss(d.y,p),roc_auc_score(d.y,p)],
                               [r.AP,r.Brier,r.logloss,r.AUC],rtol=0,atol=1e-10)


def main():
    manifest=json.loads((OUT/'response.json').read_text())
    for name,digest in manifest.items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    checks=dict(assets=len(manifest),fold_checks=0,survey_checks=0,archive_checks=0)
    workload=[]
    for panel in ['chronological','folds_z','folds_noz']:
        d=read(panel)
        assert d.parent.is_unique and d.oid.is_unique
        for r in read('phase_metrics').query("panel==@panel").itertuples():
            verify(d,d[r.arm],r)
            checks['fold_checks']+=1
        if 'Superphot' not in d:
            continue
        assert not d.subtype.eq('SN IIb').any()
        for a in ['Superphot','prior_corrected','physical_blend','fusion_blend','pair']:
            rank=d[a].rank(method='max',ascending=False)
            for k in [30,100,int(d.Superphot_class.eq(2).sum())]:
                s=rank<=k
                workload.append(dict(panel=panel,arm=a,budget=k,used=s.sum(),hit=int(s@d.y),
                         sparse=int((s&d.n.lt(14))@d.y),precision=(s@d.y)/s.sum(),recall=(s@d.y)/d.y.sum()))
    pd.DataFrame(workload).to_csv(CACHE/'workload.csv',index=False)
    for case in ['spec','none']:
        d=read('binary_'+case)
        assert d.oid.is_unique and len(d)==1016
        for r in read('binary_metrics').query("mode==@case").itertuples():
            g={'all':d,'overlap':d[d.conditional.notna()],'sparse':d[d.n_visits<25],
               'matched_1to3':d[d.matched]}[r.panel]
            verify(g,g[r.arm],r)
            checks['archive_checks']+=1
    for panel in ['z','noz']:
        d=read('matched_'+panel)
        assert d.parent.is_unique and d.oid.is_unique and (d.y==d.Label.eq(4)).all()
        for r in read('matched').query("panel==@panel").itertuples():
            verify(d,d[r.arm],r)
    decisions=[]
    rep=read('replay').set_index('parent')
    assert len(rep)==3414 and rep.index.is_unique
    for survey in ['ZTF','ATLAS']:
        d=read('queue_'+survey).set_index('parent')
        t=read('thin_'+survey).set_index('parent')
        ref=d[['final_Ia','final_II','final']].values
        diff=np.abs(rep.loc[d.index,CL].values-ref)
        checks[survey]=dict(parents=len(d),max_raw_replay_error=float(diff.max()))
        np.testing.assert_allclose(diff,0,rtol=0,atol=1e-10)
        for name,df,prefix in [('check_thin_',t,'final'),('check_blind_',d,'blind')]:
            q=pd.read_csv(CACHE/(name+survey+'.csv'),index_col=0,float_precision='round_trip')
            np.testing.assert_allclose(q[CL].values,df.loc[q.index,[prefix+'_Ia',prefix+'_II',prefix]].values,
                                       atol=1e-10,rtol=0)
        for r in read('candidates').query("survey==@survey").itertuples():
            g=d if r.view=='base' else t
            verify(g,g[r.arm],r)
            keep=g.groupby('year')[r.arm].rank(method='max',ascending=False)<=10
            assert r.hit==keep@g.y and r.IIb==(keep&g.label.eq('SN IIb')).sum()
            checks['survey_checks']+=1
        for a in ['final','blind']:
            for ref in (['base','routed','flat'] if a=='final' else ['base','no_z']):
                baseline=allocate(d[ref],d.n_seen,d.year)
                for quota in [0,3]:
                    s=allocate(d[a],d.n_seen,d.year,sparse_slots=quota)
                    assert (s.groupby(d.year).sum()==10).all()
                    add=int((s&~baseline)@d.y)
                    lose=int((~s&baseline)@d.y)
                    if quota:
                        assert (s==d[a+'_reserve']).all()
                    stable=s&allocate(t[a],t.n_seen,t.year,sparse_slots=quota)
                    decisions.append(dict(survey=survey,arm=a,ref=ref,reserved=quota,
                        add=add,lose=lose,p_value=binomtest(add,add+lose).pvalue if add+lose else 1.,
                        stable=int(stable@d.y),retained=int(stable.sum())))
    # Boundary ties are never filled by file order.
    assert not allocate(pd.Series([1.,1.]),[10,10],[2021,2021],budget=1).any()
    pd.DataFrame(decisions).to_csv(CACHE/'switches.csv',index=False)
    checks['history']=json.loads((OUT/'checks.json').read_text())
    (CACHE/'verified.json').write_text(json.dumps(checks,indent=2))
    print(checks)


if __name__=='__main__':
    main()
