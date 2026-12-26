"""Check identities and quantify retrospective score limits. No model or policy tuning here."""
import joblib
import pandas as pd
import numpy as np
from early_fetch import ROOT
from early_decisions import inputs
from early_policy import QUEUE_ONLY
from precision_metrics import decision,cohort,cost_ratio
from threadpoolctl import threadpool_limits

def audit():
    d,b,prior,pair,screen=inputs()
    r=pd.read_csv(ROOT/'results.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    assert r.index.is_unique and r.preserve.equals(d.preserve) and r.old_cut.equals(d.old_cut)
    tr=cohort().query("status=='train'")
    o=pd.read_csv(ROOT/'competing_oof.csv',index_col='parent',float_precision='round_trip').loc[tr.index]
    p=pd.read_csv(ROOT/'fixed_both_oof.csv',index_col='parent').loc[tr.index]
    assert o.index.intersection(d.index).empty and o.index.is_unique
    model,cuts=joblib.load(ROOT/'competing.joblib')
    for cut,level in [('all',0.),('loose',.1),('cost',1.)]:
        ok=tr.family.eq('Ibc')&(cost_ratio(p.values,prior)>=level)
        np.testing.assert_allclose(cuts[cut],o[ok].max())
    # Thresholds in this block depend on outcomes. They never enter the inference module.
    viable=(10*np.sqrt(pair.fixed_ratio*screen.ratio)>=1)&~r.reject_iib&(r.ia_log_odds<=cuts.loose.Ia)
    screened=r.auto_score.where(viable,0.)
    assert ((screened>1)==r.automatic_screened).all()
    panel=screened.where(r.ia_votes.eq(0),0.)
    assert ((panel>1)==r.automatic_panel).all()
    out=[]
    for name,score in [('reference',d.final),('previous',b.new_ratio),('screened',screened),
                       ('panel',panel),('queue_only',r.auto_score.where(r.panel_queue,0.))]:
        for cap in [20,36,'any65','original65']:
            if cap in [20,36]:
                keep=score>np.sort(score[d.y==0])[::-1][cap]
            else:
                cut=score[d.preserve].min() if cap=='original65' else score[d.y==1].nlargest(65).min()
                if cut<=0:continue
                keep=score>=cut
            out.append(dict(rank=name,budget=cap,**decision(d,keep)))
    post=pd.DataFrame(out)
    post.to_csv(ROOT/'posthoc.csv',index=False)
    print(post[['rank','budget','tp','fp','retained','IIb']].to_string(index=False))
    # Test the actual event sets, separate from total counts.
    checked=['confirmed_filter','confirmed_expansion','screened_queue','screened_recovery','screened_union',
             'panel_queue','panel_recovery','panel_union']
    assert r.loc[d.preserve,checked].all().all()
    assert r.loc[b.expanded_queue&d.y.eq(1),'screened_queue'].all()
    assert r.loc[b.new_call&d.y.eq(1),'automatic_screened'].all()
    assert (r.screened_queue<=r.screened_recovery).all() and (r.screened_recovery<=r.screened_union).all()
    assert (r.screened_union>=r.automatic_screened).all()
    assert r.loc[b.expanded_queue&d.y.eq(1),'panel_queue'].all()
    assert r.loc[b.new_call&d.y.eq(1),'automatic_panel'].all()
    assert (r.panel_queue<=r.panel_recovery).all() and (r.panel_recovery<=r.panel_union).all()
    assert (r.panel_union>=r.automatic_panel).all()
    assert (r.at36&d.y.eq(0)).sum()==36
    coverage=pd.read_csv(ROOT/'coverage.csv',index_col='parent').loc[d.index]
    f=pd.read_parquet(ROOT/'forced.parquet')
    assert ((f.dt>=-40)&(f.dt<=21)&(f.error>0)).all()
    s=f[f.source.ne('YSE')]
    print('supplemental epochs',len(f),'negative',int((f.flux<0).sum()),'non-YSE parents',
          s.parent.nunique(),'non-YSE before',s[s.dt<0].parent.nunique())
    for name,k in [('later',d.n>0),('reference',d.old_cut),('remaining',r.panel_queue&(d.y==0))]:
        print(name,coverage[k].groupby('kind')[['forced','pre','haslim','optical','w1']].sum().to_dict())
    additions=r.loc[r.panel_queue&~d.old_cut,['label','oid']]
    print('added',additions.to_dict('index'))
    print('IIb rejected',r.index[d.old_cut&d.label.eq('SN IIb')&~r.panel_queue].tolist())
    print('IIb from previous 36 still selected',sum(d.label.eq('SN IIb')&r.at36&r.panel_queue))
    left=r[r.panel_queue&(r.y==0)].copy()
    left.join(coverage[['pre','haslim','optical','w1']]).to_csv(ROOT/'remaining.csv')
    print('remaining',left.label.value_counts().to_dict())
    assert len(left)==46 and len(additions)==3 and additions.index.is_unique

def optional_inputs():
    from early_predict import EarlyCandidate
    from early_physics import inputs as observations
    p,c,u,f=observations()
    later=p[p.status.eq('later')]
    # Standalone operation with no queue, auxiliary measurements, host or redshift.
    key=later.bands.idxmin()
    model=EarlyCandidate()
    info=p.loc[[key],['ext0','ext1']]
    a=model.predict({key:c[key]},info)
    assert not set(QUEUE_ONLY)&set(a) and np.isfinite(a.values.astype(float)).all()
    assert a.forced_log_adjustment.iloc[0]==0.
    # A renamed object with identical inputs cannot change any automatic decision.
    q=model.predict({'copy':c[key]},info.rename(index={key:'copy'}),queue=pd.Series([False],index=['copy']))
    np.testing.assert_allclose(a.values.astype(float),q[a.columns].values.astype(float),rtol=1.e-9)
    print('Optional input and ID-invariance checks passed',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        audit()
        optional_inputs()

