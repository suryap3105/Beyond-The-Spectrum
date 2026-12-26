"""Propagate each ablation through selection and cross-fitted competing-class calibration."""
import numpy as np
import pandas as pd
import sys
import joblib
from threadpoolctl import threadpool_limits
from early_fetch import ROOT
from early_policy import decide
from early_train import assemble,crossfit
from early_reject import run as train_competing
from early_decisions import inputs
from precision_data import bank,DEST
from precision_metrics import cohort,decision,cost_ratio

def run(refit=True,fit_only=False):
    d,b,prior,pair,screen=inputs()
    p=cohort()
    tr=p[p.status.eq('train')]
    physical=pd.read_parquet(ROOT/'early_fixed.parquet')
    host=pd.read_parquet(ROOT/'host.parquet')
    if refit:
        X=assemble(bank(p.index),[bank(p.index,j) for j in [30,60]],
                   pd.read_parquet(DEST/'sed_base.parquet'),physical,host,'fixed')
        for name in ['shape','limits','host']:
            crossfit(X[name],tr).to_csv(ROOT/f'fixed_{name}_oof.csv')
            train_competing(name)
    if fit_only:return
    r=pd.read_csv(ROOT/'results.csv',index_col='parent').loc[d.index]
    physics=physical.loc[d.index]
    risks=pd.read_parquet(ROOT/'risks.parquet').loc[d.index]
    arms=['fixed','free']
    heads=[pd.read_parquet(ROOT/f'families_{j}.parquet').loc[d.index] for j in arms]
    cover=10*np.sqrt(pair.fixed_ratio*screen.ratio)
    results=[]
    calls={}
    def test(name,block='both',pool='transfer',flux=True,iib=True,ia=True):
        ratios=[cost_ratio(head[block].values,prior) for head in heads]
        expert=joblib.load(ROOT/f'fixed_{pool}.joblib')
        rate=expert.prior
        risk=[risks[j+'_'+pool].values if iib else np.zeros(len(d)) for j in arms]
        stem='competing' if block=='both' else 'competing_'+block
        _,cut=joblib.load(ROOT/(stem+'.joblib'))
        comp=pd.read_parquet(ROOT/(stem+'.parquet')).loc[d.index]
        aux=physics.copy()
        if not ia:cut.loc['Ia','loose']=np.inf
        if not flux:aux.loc[:,aux.columns.str.startswith('signed_')]=0.
        q=decide(b.new_ratio.values,cover.values,pair.free_ratio.values,d.old_cut.values,
                 ratios,risk,rate,b.cool_gain.values,aux,comp,cut)
        # Leave out every competing-class model that consumes the removed inputs.
        clear=np.ones(len(d),bool)
        if ia:
            for tag in ['shape','limits','host']:
                if block!='both' and tag not in ('shape',block):continue
                stem='competing_'+tag
                _,thresholds=joblib.load(ROOT/(stem+'.joblib'))
                pr=pd.read_parquet(ROOT/(stem+'.parquet')).loc[d.index]
                clear&=pr.Ia.le(thresholds.loose.Ia).values
        q.update(panel_queue=q['screened_queue']&clear,panel_recovery=q['screened_recovery']&clear,
                 automatic_panel=q['automatic_screened']&clear,automatic_panel_recovery=q['automatic_screened_recovery']&clear)
        for policy in ['screened_queue','screened_recovery','automatic_screened','automatic_screened_recovery',
                       'panel_queue','panel_recovery','automatic_panel','automatic_panel_recovery']:
            flag=q[policy]
            if name=='all':np.testing.assert_array_equal(flag,r[policy])
            results.append(dict(inputs=name,policy=policy,**decision(d,flag)))
            calls[(name,policy)]=flag
    test('all')
    test('no_signed',flux=False)
    test('no_host',block='limits')
    test('no_limits',block='host')
    test('no_host_or_limits',block='shape')
    test('previous_pool',pool='original')
    test('ztf_only',pool='expanded')
    test('no_new_IIb',iib=False)
    test('no_competing',ia=False)
    test('no_new_data',block='shape',pool='original',flux=False)
    out=pd.DataFrame(results)
    out.to_csv(ROOT/'ablation.csv',index=False)
    pd.DataFrame(calls,index=d.index).to_parquet(ROOT/'ablation.parquet')
    print(out[out.policy.isin(['panel_queue','automatic_panel'])][
        ['inputs','policy','tp','fp','retained','IIb','Ia','II_other']].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(refit='--cached' not in sys.argv,fit_only='--fit' in sys.argv)

