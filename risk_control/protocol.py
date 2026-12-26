"""Use inner labels only for model selection. Seal scores before reading any calibration label."""
from data import *
from umbrella import minimum,rank,bound,calibrate,decisions,ALPHA,DELTA
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.special import logit
import importlib.metadata as im
PRIMARY='combined'
ARMS=['physical','baseline','temporal','combined','physical_blind','combined_blind']
FLOOR=-1e6
SPEC=dict(alpha=ALPHA,delta=DELTA,minimum=minimum(),primary=PRIMARY,primary_horizon=90,
          recall=74/107,identities=74,maximum_historical_fp=20,days=DAYS,
          admission_inner_recall=.85,weights=[.25,.5,.75],seed=SEED,arms=ARMS,
          protocol='R1',outcome='ZTF Ibc vs Ia and II including IIb',
          verification=dict(top=1.,near=.35,admitted=.10,below=.035,sparse_multiplier=1.7,no_fit_multiplier=1.8,minimum=2,seed=14721))
def observations(stage):
    return {'base':pd.read_parquet(W/f'{stage}_baseline.parquet'),
            'sparse':pd.read_parquet(W/f'{stage}_sparse.parquet')}
def raw_scores(phys,base,sparse):
    assert base.index.equals(phys.index) and sparse.index.equals(base.index)
    r=pd.DataFrame(index=base.index)
    r['baseline']=logit(base.Ibc.clip(1e-6,1-1e-6))+np.log(2.)
    r['sparse']=logit(sparse.Ibc.clip(1e-6,1-1e-6))+np.log(4.)
    r['temporal']=.25*r.baseline+.75*r['sparse']
    for col,key in [('physical','known'),('physical_blind','free')]:
        r[col]=phys[key+'_score']
        assert r[col].isna().equals(phys[key+'_status'].ne('fit'))
    r['IIb']=sparse.IIb
    r['pec']=sparse.pec
    r['phy_IIb']=phys.known_IIb
    r['phy_pec']=phys.known_pec
    return r
def day(stage,h,temporal):
    ph=pd.read_parquet(W/f'{stage}_physical_{h}.parquet')
    scores=raw_scores(ph,temporal['base'].xs(h,level=1),temporal['sparse'].xs(h,level=1))
    return scores
def mix(p,t,w):return ((1-w)*p+w*t).where(p.notna(),t)
def gates(scores,labels):
    out={}
    for key in ['physical','physical_blind','baseline','temporal']:
        z=scores.loc[labels,key].dropna()
        if not len(z):raise ValueError('No supported positives in inner selection')
        # Include all ties. At least 85% of supported inner positives are admitted.
        out[key]=float(np.sort(z)[int(np.floor((1-SPEC['admission_inner_recall'])*len(z)))])
    return out
def apply(r,cut,w):
    table=pd.DataFrame(index=r.index)
    for arm in ARMS:
        if arm.startswith('combined'):
            key='physical_blind' if arm.endswith('blind') else 'physical'
            accept=(r[key]>=cut[key])|(r.temporal>=cut['temporal'])
            s=mix(r[key],r.temporal,w)
        else:
            accept=r[arm]>=cut[arm]
            s=r[arm]
        table[arm+'_admit']=accept
        table[arm+'_raw']=s
        table[arm]=s.where(accept,FLOOR)
        assert np.isfinite(table[arm]).all()
    return table
def files():
    paths=[W/'sources.json',W/'parents.parquet',W/'visits.joblib',W/'spm.joblib',W/'flow.csv']
    paths += [W/(k+'_truth.csv') for k in ['fit','inner','refit_only']]
    paths += [R/(k+'.py') for k in ['data','fits','synthetic','physical','temporal','protocol','umbrella','verify_sample']]
    paths += [f for f in W.glob('*.parquet') if f.name.startswith(('features_','physical_','inner_','final_'))]
    paths += list(W.glob('*.pt'))+list(W.glob('*_known.joblib'))+list(W.glob('*_free.joblib'))
    return {p.name:sha(p) for p in paths}
def seal():
    if (W/'protocol.json').exists():raise RuntimeError('Programme already sealed')
    verify()
    m,_=data()
    ins=observations('inner')
    fns=observations('final')
    valid=m.index[m.role.eq('inner')&m.survey.eq('ZTF')]
    y=truth(['inner']).loc[valid].map(group).eq(1)
    choices=[]
    dev=day('inner',90,ins).loc[valid]
    for w in SPEC['weights']:
        s=mix(dev.physical,dev.temporal,w)
        choices.append(dict(temporal=w,ap=average_precision_score(y,s),pauc=roc_auc_score(y,s,max_fpr=.05)))
    weight=max(choices,key=lambda v:(v['ap']+v['pauc'],-abs(v['temporal']-.5)))['temporal']
    cfg=dict(**SPEC,versions={k:im.version(k) for k in ['torch','numpy','pandas','lightgbm','scikit-learn','scipy']},
             selected_weight=weight,inner_trials=choices,files=files(),cuts={})
    frames=[]
    for h in DAYS:
        v=day('inner',h,ins).loc[valid]
        cut=gates(v,y)
        cfg['cuts'][str(h)]=cut
        r=day('final',h,fns)
        sup=pd.read_parquet(W/f'features_{h}.parquet').loc[r.index]
        q=apply(r,cut,weight).join(r[['IIb','pec','phy_IIb','phy_pec','sparse']]).join(sup)
        q['horizon']=h
        frames.append(q)
    scores=pd.concat(frames).rename_axis('parent').reset_index().set_index(['parent','horizon'])
    assert scores.index.is_unique and len(scores)==len(m[m.role.isin(['outer','calibration'])])*len(DAYS)
    scores.to_parquet(W/'scores.parquet')
    cfg['scores']=sha(W/'scores.parquet')
    dump(W/'protocol.json',cfg)
    print('Model and score lock',sha(W/'protocol.json'),weight,flush=True)
def check():
    cfg=json.loads((W/'protocol.json').read_text())
    assert cfg['files']==files() and cfg['scores']==sha(W/'scores.parquet')
    assert all(cfg[k]==v for k,v in SPEC.items())
    return cfg
def calibrate_once():
    if (W/'thresholds.json').exists():raise RuntimeError('Thresholds already locked')
    cfg=check()
    m=pd.read_parquet(W/'parents.parquet')
    y=truth(['calibration']).map(group)
    assert set(y.index)==set(m.index[m.role.eq('calibration')])
    scores=pd.read_parquet(W/'scores.parquet')
    records=[]
    predictions=[]
    for h in DAYS:
        q=scores.xs(h,level='horizon')
        for survey in ['ZTF','ATLAS']:
            ids=m.index[m.survey.eq(survey)&m.role.eq('calibration')]
            neg=ids[y.loc[ids]!=1]
            assert not len(neg.intersection(m.index[m.role.eq('outer')]))
            subset=q.loc[m.loc[q.index].survey.eq(survey)].copy()
            for arm in ARMS:
                sc=q.loc[neg,arm]
                npres=calibrate(sc)
                tau=npres['threshold']
                records.append(dict(survey=survey,arm=arm,horizon=h,positives=len(ids)-len(neg),
                       **npres,calibration_fp=int((sc>tau).sum()) if tau is not None else None,
                       alpha=ALPHA,delta=DELTA,minimum=minimum(),identity_sha=hashlib.sha256('\n'.join(sorted(neg)).encode()).hexdigest()))
                subset[arm+'_call']=decisions(subset[arm],subset[arm+'_admit'],False,tau)
            subset['horizon']=h
            predictions.append(subset)
    out=pd.concat(predictions).rename_axis('parent').reset_index().set_index(['parent','horizon'])
    out.to_parquet(W/'locked.parquet')
    dump(W/'thresholds.json',dict(protocol=sha(W/'protocol.json'),truth=sha(W/'calibration_truth.csv'),
                    decisions=sha(W/'locked.parquet'),rows=records))
    print('Threshold lock',sha(W/'thresholds.json'),flush=True)
def locked():
    cfg=check()
    params=json.loads((W/'thresholds.json').read_text())
    assert sha(W/'locked.parquet')==params['decisions'] and sha(W/'protocol.json')==params['protocol']
    assert sha(W/'calibration_truth.csv')==params['truth']
    return cfg,pd.DataFrame(params['rows']),pd.read_parquet(W/'locked.parquet')
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='calibrate':calibrate_once()
    else:raise ValueError('Choose seal or calibrate')

