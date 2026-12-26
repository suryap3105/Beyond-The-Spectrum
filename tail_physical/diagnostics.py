"""One retrospective diagnostic. No trained model is loaded or called."""
from identity import HERE,ROOT,OLD,R,OUT,PRE,CFG,frame,git,write,digest
import json,hashlib,io
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from importlib.metadata import version

def wilson(x,n):
    if n==0:return [None]*3
    p=x/n
    z=norm.ppf(.975)
    c=(p+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return p,max(c-w,0.),min(c+w,1.)
def rate(name,x,n):
    return dict(zip((name,name+'_lo',name+'_hi'),wilson(x,n)))
def reported(name):
    t=pd.read_csv(ROOT/name)
    if 'configuration_sha256' in t:
        assert set(t.configuration_sha256)<=set([digest(R/'protocol.json'),digest(R/'sources.json')])
    return t
def metric(source,scope,y,c):
    assert y.notna().all() and c.notna().all()
    tp=int((y&c).sum());fp=int((~y&c).sum())
    return dict(source=source,scope=scope,n=len(y),ibc=y.sum(),controls=(~y).sum(),tp=tp,fp=fp,
        **rate('recall',tp,y.sum()),**rate('fpr',fp,(~y).sum()))
def history(keys,valid):
    b=pd.read_csv(OLD/'results/frozen_dev.csv')
    assert b.parent.is_unique and b.parent.map(keys).eq(b.oid).all()
    h=[]
    for scope,sub in [('0.8 archived validation, abstentions retained',b),('0.8 supported',b[b.reason.eq('supported')])]:
        for arm in ['H','B']:
            h.append(metric(arm,scope,sub.family.eq('Ibc'),sub[arm+'_call']))
    # Filter serialized records by the already verified pair before decoding any decision field.
    with (ROOT/'ibc_comparison/direct/events.csv').open('rb') as f:
        head=f.readline()
        pairs={str(k).encode()+b','+str(v).encode() for k,v in valid.oid.items()}
        raw=io.BytesIO(head+b''.join(line for line in f if b','.join(line.split(b',',2)[:2]) in pairs))
    a=pd.read_csv(raw,usecols=['parent','oid','arm','period','family','automatic','protected']).query("arm=='assisted'").set_index('parent')
    assert a.index.is_unique and set(a.index)==set(valid.index) and a.period.eq('2021-23').all()
    a=a.loc[valid.index]
    assert a.oid.eq(valid.oid).all()
    a['y']=a.family.eq('Ibc')
    for arm in ['automatic','protected']:h.append(metric(arm,'2021-23',a.y,a[arm]))
    assert [(r['tp'],r['fp']) for r in h[-2:]]==[(71,20),(74,39)]
    return a[['y','protected','automatic']],h

def counts(q,score):
    controls=np.sort(q.loc[~q.y,score].values)
    assert np.isfinite(q[score]).all()
    return pd.Series(len(controls)-np.searchsorted(controls,q[score],side='left'),index=q.index)

def horizons(cfg,spec,seal,safe,keys):
    t=safe[(safe.survey=='ZTF')&safe.block.isin(['2021-23','calibration'])]
    a=t[t.block=='2021-23']
    cal=t[t.role=='calibration']
    assert (len(t),len(a),len(cal))==(3263,2764,499)
    history_rows,hist=history(keys,a)
    assert digest(R/'calibration_truth.csv')==seal['truth']
    with (R/'calibration_truth.csv').open('rb') as f:
        eligible={k.encode() for k in cal.index}
        raw=io.BytesIO(f.readline()+b''.join(line for line in f if line.split(b',',1)[0] in eligible))
    y=pd.read_csv(raw,index_col='parent').label.isin(['SN Ib','SN Ic','SN Ib/c','SN Ic-BL'])
    assert y.index.is_unique and set(y.index)==set(cal.index) and y.sum()==25
    labels=pd.concat([history_rows,pd.DataFrame({'y':y})])
    # Predicate pushdown to the exact certified names. No later-period rows retained.
    scores=pd.read_parquet(R/'locked.parquet',filters=[('parent','in',list(t.index)),('horizon','in',cfg['windows'])])
    assert scores.index.is_unique and len(scores)==2*len(t) and set(scores.index.get_level_values('parent'))==set(t.index)
    rows=[];quants=[];top=[];lookup={};tau={};cutset=[]
    wt=spec['selected_weight']
    neg=sorted(y.index[~y])
    identity=hashlib.sha256('\n'.join(neg).encode()).hexdigest()
    for day in cfg['windows']:
        f=scores.xs(day,level='horizon').loc[t.index].join(labels)
        f['auto']=f.combined_call.eq('automatic')
        par=next(k for k in seal['rows'] if k['survey']=='ZTF' and k['arm']=='combined' and k['horizon']==day)
        assert par['identity_sha']==identity and par['rank']==par['n']==len(neg)==474
        tau[day]=par['threshold']
        high=f.loc[neg].sort_values('combined',ascending=False)
        assert tau[day]==high.combined.iloc[0] and f.auto.eq(f.combined.gt(tau[day])).all()
        assert f.combined_admit.eq(f.physical_admit|f.temporal_admit).all()
        assert f.span.le(day+.00001).all()
        assert f.status.eq('insufficient').eq((f.n<cfg['minimum_fit_observations'])|(f.span<cfg['minimum_span_days'])).all()
        assert f.status.eq('fit').eq(f.physical_raw.notna()).all()
        f['margin']=f.combined_raw-tau[day]
        cutset.append({**par,**spec['cuts'][str(day)],'second':high.combined.iloc[1],
                       'top_gap':high.combined.iloc[0]-high.combined.iloc[1]})
        for rank,(name,r) in enumerate(high.iloc[:2].iterrows(),1):
            other=scores.xs(150-day,level='horizon').loc[name]
            top.append(dict(day=day,rank=rank,parent=name,n=r.n,fit=r.status,physical=r.physical_raw,
                temporal=r.temporal_raw,score=r.combined,other_day=150-day,other_n=other.n,other_physical=other.physical_raw,
                other_temporal=other.temporal_raw,other_score=other.combined_raw))
        for key,ids in [('ZTF calibration',cal.index),('2021-23',a.index)]:
            q=f.loc[ids].copy()
            if key=='2021-23':
                q['C']=counts(q,'combined')
                lookup[day]=q
            hist.append(metric('R1 combined day '+str(day),key,q.y,q.auto))
            for target,g in [('all',q),('Ibc',q[q.y]),('control',q[~q.y])]:
                k=int(g.status.eq('fit').sum())
                rows.append(dict(population=key,day=day,target=target,parents=len(g),n_median=g.n.median(),
                    span_median=g.span.median(),fitted=k,insufficient=g.status.eq('insufficient').sum(),
                    failed=g.status.eq('failed').sum(),physical=g.physical_admit.sum(),temporal=g.temporal_admit.sum(),
                    union=g.combined_admit.sum(),automatic=g.auto.sum(),**rate('fit_rate',k,len(g)),
                    **rate('admit_rate',g.combined_admit.sum(),len(g)),**rate('call_rate',g.auto.sum(),len(g))))
                for feature in ['n','span','physical_raw','temporal_raw','combined_raw','combined','margin']:
                    s=g[feature].dropna()
                    quants.append(dict(population=key,day=day,target=target,feature=feature,n=len(s),
                        **{f'q{p:g}':v for p,v in s.quantile(cfg['quantiles']).items()}))
    write('horizons.csv',rows);write('quantiles.csv',quants);write('control_extremes.csv',top)
    write('cuts.csv',cutset);write('frozen_recounts.csv',hist)
    u,v=lookup[60],lookup[90]
    assert u.index.equals(v.index)
    move=pd.DataFrame(index=u.index)
    move['class']=np.where(u.y,'Ibc','control')
    for h,e in [(60,u),(90,v)]:
        for field in ['auto','combined_admit','combined_raw','margin','physical_raw','temporal_raw','n','status','C']:
            move[field+str(h)]=e[field]
    move['change']=np.select([u.auto&v.auto,u.auto, v.auto],['retained','lost','gained'],default='neither')
    both=u.status.eq('fit')&v.status.eq('fit')
    move['both_fit']=both
    move['physical_delta']=((v.physical_raw-u.physical_raw)*(1-wt)).where(both)
    move['temporal_delta']=((v.temporal_raw-u.temporal_raw)*wt).where(both)
    move['threshold_delta']=tau[60]-tau[90]
    move['support_or_fallback_delta']=(v.combined_raw-u.combined_raw).where(~both)
    move['margin_delta']=v.margin-u.margin
    assert np.allclose(move.margin_delta,move[['physical_delta','temporal_delta','threshold_delta','support_or_fallback_delta']].sum(axis=1))
    move['C_delta']=v.C-u.C
    move['s90_exceeds_t60']=v.combined_raw.gt(tau[60])
    move['s60_at_or_below_t90']=u.combined_raw.le(tau[90])
    move['lost_gate']=u.combined_admit&~v.combined_admit
    move['rank_worse']=v.C.gt(u.C)
    move['same_prefix']=v.n.eq(u.n)
    move['only_threshold_changed_score_fixed']=np.isclose(v.combined_raw,u.combined_raw,rtol=0,atol=1e-8)
    write('paired_horizons.csv',move.reset_index())
    summary=move.groupby(['class','change']).agg(parents=('auto60','size'),lost_gate=('lost_gate','sum'),
        both_fit=('both_fit','sum'),same_n=('same_prefix','sum'),rank_worse=('rank_worse','sum'),
        s90_gt_t60=('s90_exceeds_t60','sum'),s60_le_t90=('s60_at_or_below_t90','sum'),
        mean_physical_delta_both_fit=('physical_delta','mean'),mean_temporal_delta_both_fit=('temporal_delta','mean'),
        threshold_term=('threshold_delta','first'),mean_margin_delta=('margin_delta','mean'),
        median_C60=('C60','median'),median_C90=('C90','median')).reset_index()
    write('transitions.csv',summary)
    return lookup

def pauc(plan,w,cap):
    order,ends,pos,ny,nc=plan
    ww=w[order]
    y=np.r_[0.,np.cumsum(ww*pos)[ends]/ny]
    x=np.r_[0.,np.cumsum(ww*~pos)[ends]/nc]
    i=np.searchsorted(x,cap,side='right')
    assert x[-1]==y[-1]==1 and i<len(x)
    p=y[i-1]+(y[i]-y[i-1])*(cap-x[i-1])/(x[i]-x[i-1])
    area=(np.diff(x[:i])@(y[1:i]+y[:i-1])+(cap-x[i-1])*(p+y[i-1]))*.5
    return area,.5*(1+(area-.5*cap**2)/(cap-.5*cap**2))
def tail(cfg,q):
    records=[];per=[];ops=[]
    rng=np.random.default_rng(cfg['seed'])
    for view in cfg['score_views']:
        suffix='_raw' if view=='raw_supported' else ''
        ok=[q[k+suffix].notna() for k in cfg['arms']]
        assert ok[0].equals(ok[1])
        g=q[ok[0]]
        y=g.y.to_numpy()
        pos=np.flatnonzero(y); neg=np.flatnonzero(~y)
        # Pair the two arms within a view. Resample parents independently in each class.
        plans={};results={}
        for arm in cfg['arms']:
            col=arm+suffix
            s=g[col].to_numpy()
            order=np.argsort(-s,kind='stable')
            ends=np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
            plan=(order,ends,y[order],len(pos),len(neg))
            plans[arm]=plan
            common=dict(view=view,arm=arm,n=len(g),Ibc=len(pos),controls=len(neg))
            for cap in cfg['fpr_limits']:
                raw,std=pauc(plan,np.ones(len(g)),cap)
                assert np.isclose(std,roc_auc_score(y,s,max_fpr=cap),rtol=1e-11,atol=1e-12)
                results[arm,cap]=[dict(**common,limit=cap,area=raw,standardized=std),[]]
            z=g.loc[g.y,['protected','automatic',arm+'_admit']].copy()
            z.columns=['protected','previous_automatic','admitted']
            z['C_i']=counts(g,col).loc[z.index]
            z['view']=view;z['arm']=arm;z['score']=g.loc[z.index,col]
            z['controls']=len(neg)
            per.extend(z.reset_index().to_dict('records'))
            assert len(z)==q.y.sum()
            fp=np.r_[0,np.cumsum(~y[order])[ends]]
            tp=np.r_[0,np.cumsum(y[order])[ends]]
            for budget in cfg['fp_budgets']:
                i=np.flatnonzero(fp<=budget)[-1]
                got=z.C_i.le(budget)
                assert got.sum()==tp[i]
                ops.append(dict(**common,budget=budget,fp=fp[i],attainable=fp[i]==budget,tp=tp[i],
                    protected=z.protected.sum(),protected_in_budget=(got&z.protected).sum(),
                    **rate('recall',tp[i],len(pos)),**rate('fpr',fp[i],len(neg))))
        for _ in range(cfg['resamples']):
            w=np.bincount(np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))],minlength=len(g))
            for (arm,cap),(row,acc) in results.items():
                acc.append(pauc(plans[arm],w,cap))
        for key,(row,acc) in results.items():
            lo,hi=np.quantile(acc,[.025,.975],axis=0)
            records.append(dict(**row,area_lo=lo[0],area_hi=hi[0],std_lo=lo[1],std_hi=hi[1]))
    write('partial_auc.csv',records);write('per_positive.csv',per);write('tail_counts.csv',ops)

def aggregate(cfg,lookup):
    a=reported('sparse/admission_recovery.csv')
    b=reported('validation/chronological.csv')
    c=reported('validation/annual_monitor.csv')
    d=reported('validation/distribution_shift.csv')
    out=[]
    for h in cfg['windows']:
        for key in ['2021-23','2024','2025','2026','all_outer']:
            g=a[a.period.eq(key)&a.horizon.eq(h)].set_index('arm')
            assert g.index.is_unique
            r=g.loc['combined']
            row=b[b.period.eq(key)&b.horizon.eq(h)&b.arm.eq('combined')].iloc[0]
            assert row.tp==r.final_tp and row.fp==r.final_fp
            if key=='2021-23':
                q=lookup[h]
                assert (r.parents,r.admitted,r.final_tp,r.final_fp)==(len(q),q.combined_admit.sum(),(q.y&q.auto).sum(),(~q.y&q.auto).sum())
            out.append(dict(period=key,day=h,n=r.parents,Ibc=r.ibc,controls=r.controls,insufficient=r.unknown_fit-r.numerical_failures,
                failed=r.numerical_failures,fitted=r.parents-r.unknown_fit,physical=g.loc['physical','admitted'],
                temporal=g.loc['temporal','admitted'],union=r.admitted,admitted_ibc=r.admitted_ibc,
                tp=row.tp,fp=row.fp,**rate('fit',r.parents-r.unknown_fit,r.parents),**rate('recall',row.tp,r.ibc),
                **rate('fpr',row.fp,r.controls),**rate('admit',r.admitted,r.parents)))
    r=pd.DataFrame(out)
    for h,g in r.groupby('day'):
        summary=g.iloc[-1]
        for col in ['n','Ibc','controls','fitted','physical','temporal','union','tp','fp']:
            assert summary[col]==g.iloc[:-1][col].sum()
    assert r.loc[r.period.eq('all_outer'),['tp','fp']].values.tolist()==[[26,26],[5,5]]
    write('aggregate_only.csv',out)
    yearly=[]
    for row in c[c.survey.eq('ZTF')].itertuples():
        yr=row.period
        t=d[d.period.eq(yr if yr>2020 else 2021)].set_index('feature')
        extra={k:t.at[k,'median_eval' if yr>2020 else 'median_cal'] for k in ['n','span','cadence','max_gap','depth','peak','snr']}
        yearly.append(dict(year=yr,parents=row.parents,ibc=row.ibc,controls=row.controls,
            sparse=row.sparse,insufficient=row.insufficient,failed=row.failed,
            **rate('sparse_frac',row.sparse,row.parents),**rate('insufficient_frac',row.insufficient,row.parents),
            **extra,raw_median=row.score_median,raw_q99=row.score_q99))
    write('annual_support.csv',yearly)

def run():
    cfg,spec,seal,keys,table,safe=frame()
    record=json.loads((OUT/'identity.json').read_text())
    assert all(record['fully_certified_roles'].values()) and record['configuration']==CFG
    assert table.equals(pd.read_csv(OUT/'identity_by_role.csv'))
    assert digest(R/'sources.json')==spec['files']['sources.json']
    old=json.loads((R/'sources.json').read_text())
    assert digest(ROOT/'ibc_comparison/direct/events.csv')==old['ibc_comparison/direct/events.csv']
    assert digest(R/'scores.parquet')==spec['scores']
    lookup=horizons(cfg,spec,seal,safe,keys)
    aggregate(cfg,lookup)
    tail(cfg,lookup[90])
    files=['oanet_0.8/results/frozen_dev.csv','oanet_0.8/data/processed/development.parquet',
           'oanet_0.8/preregistration/FINAL_LOCK.json','risk_control/run/parents.parquet','risk_control/run/locked.parquet',
           'risk_control/run/protocol.json','risk_control/run/thresholds.json','risk_control/run/calibration_truth.csv',
           'ibc_comparison/direct/events.csv','sparse/admission_recovery.csv','validation/chronological.csv',
           'validation/annual_monitor.csv','validation/distribution_shift.csv','ibc_comparison/automatic/external_coverage.csv']
    meta=dict(prereg=PRE,config=CFG,code=git('rev-parse','HEAD').decode().strip(),
        versions={k:version(k) for k in ['numpy','pandas','scipy','scikit-learn','pyarrow']},
        inputs={p:digest(ROOT/p) for p in files},outputs={p.name:digest(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Reconciled frozen decisions, both negative identity digests, paired margins, pAUC and tie blocks.')
if __name__=='__main__':run()
