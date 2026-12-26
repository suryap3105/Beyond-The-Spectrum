"""Development rankers only. The locked population has no scoring route here."""
import sys
from s_roster import d,code,save,csv,Path,np,pd,ast
import joblib,sklearn,lightgbm
from threadpoolctl import threadpool_limits
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
REG='2ca71222139e1bf9593bea217cad927c8b65f287'
cfg=d.read(Path('S_CONFIG.json'))
spec=cfg['model']
def setup():
    for s in ['S_CONFIG.json','S_PREREGISTRATION.md','G7_PROTOCOL.md','S_IDENTITY.md','STAGE1_REFERENCE.json','inputs/receipt.json']:
        d.committed(Path(s),rev=REG)
    d.committed(Path('s_fit.py'))
    d.guard()
    for f,h in d.read(Path('inputs/receipt.json'))['files'].items():
        d.pinned(Path('inputs')/f,h)
    P=d.read(d.tail/'P_CONFIG.json')
    d.committed(d.tail/'P_CONFIG.json',d.tail)
    assert spec['boost']=={k:v for k,v in P['candidates']['P0']['proxy']['boost'].items() if k!='weight'}
    for f,names in [('fit.py',['learn','margin']),('common.py',['group'])]:
        t=ast.parse(code(d.tail/'E'/f))
        t.body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(t.body)==len(names)
        exec(compile(t,f,'exec'),globals())
    return P

def frame():
    p=pd.read_parquet('inputs/parents.parquet')
    x=pd.read_parquet('inputs/physical.parquet')
    assert p.index.equals(x.index) and p.index.is_unique and p.trigger.is_monotonic_increasing
    assert (len(p),p.supported.sum(),len(x.columns))==(6287,6111,94)
    assert x.columns.tolist()==d.read(Path('results/receipt.json'))['feature_order']
    assert p[p.year.ge(2021)].shape[0]==4764
    r=pd.read_parquet('inputs/evidence.parquet')
    v=pd.read_parquet('inputs/release.parquet')
    r=r[r.kind.eq('report')&r.type.str.startswith(('SN I',),na=False)].copy()
    r=r[r.type.map(group).eq(r.parent.map(p.kind))]
    r['day']=pd.to_datetime(r.utc,utc=True).dt.tz_localize(None)
    v=v.loc[v.label_available_mjd.notna()].copy()
    v=v[v.subtype.map(group).eq(v.parent.map(p.kind))]
    v['day']=pd.Timestamp('1858-11-17')+pd.to_timedelta(v.label_available_mjd,unit='d')
    p['report']=p.index.map(r.groupby('parent').day.min())
    p['release']=p.index.map(v.groupby('parent').day.min())
    return p,x

def capacities(p):
    a,b=cfg['review']
    sizes=p[p.year.ge(2021)].groupby('year').size()
    assert list(sizes.index)==cfg['years']
    t=(sizes*a)//b
    need=int((2*int(sizes.sum())*a+b)//(2*b)-t.sum())
    for y in (sizes*a%b).sort_values(ascending=False,kind='stable').index[:need]:t.at[y]+=1
    return {int(k):int(v) for k,v in t.items()}

def split(p,year):
    origin=pd.Timestamp(year,1,1)
    prev=p.year.lt(year)
    complete=(p.trigger+pd.Timedelta(days=90)).lt(origin)
    assert not (complete&~prev).any()
    ok=p.report.lt(origin)|p.release.lt(origin)
    late=p.report.ge(origin)&~ok
    train=prev&complete&p.supported&~late
    test=p.year.eq(year)
    assert not (test&train).any() and (p.loc[train,'trigger']+pd.Timedelta(days=90)).lt(origin).all()
    info=dict(year=year,origin=str(origin.date()),previous=int(prev.sum()),purged=int((prev&~complete).sum()),
        no_support=int((prev&complete&~p.supported).sum()),late_report=int((prev&complete&p.supported&late).sum()),
        witnessed=int((train&ok).sum()),label_timing_unknown=int((train&~ok).sum()),train=int(train.sum()),
        train_ibc=int(p.kind[train].eq(1).sum()),last_train=str(p.trigger[train].max()),test=int(test.sum()),
        first_test=str(p.trigger[test].min()),last_test=str(p.trigger[test].max()),
        supervised_keys=d.hashlib.sha256('\n'.join(p.index[train]).encode()).hexdigest())
    assert info['previous']==sum(info[k] for k in ['purged','no_support','late_report','train'])
    return train,test,info

def hfeatures(p):
    root=Path('host2020')
    receipt=d.read(root/'receipt.json')
    d.committed(root/'receipt.json')
    t=pd.read_parquet(d.pinned(root/'features.parquet',receipt['features_sha256']))
    h=pd.read_parquet('inputs/host.parquet')
    fields=cfg['host']
    assert p.index.equals(h.index) and h.columns.tolist()==fields
    assert set(t.index)==set(p.index[p.year.eq(2020)]) and t.index.is_unique and len(t)==604
    h.loc[t.index,fields]=t[fields]
    assert not np.isinf(h.to_numpy()).any() and h.loc[t.index,'dlr'].notna().any()
    return h.add_prefix('host_')

def c2fit(x,h,y,seed):
    assert x.index.equals(h.index) and y.index.equals(x.index)
    assert sklearn.__version__=='1.6.1' and lightgbm.__version__=='4.6.0'
    med=SimpleImputer(strategy='median')
    hmed=SimpleImputer(strategy='median')
    v=med.fit_transform(x)
    hh=hmed.fit_transform(h)
    assert hh.shape==h.shape and h.nunique().gt(1).all()
    native=np.c_[v,h.to_numpy()]
    dense=np.c_[v,hh]
    y=y.to_numpy(dtype=int)
    flag=(y==1).astype(int)
    t=ExtraTreesClassifier(**spec['tree'],random_state=seed,n_jobs=2)
    assert t.__sklearn_tags__().input_tags.allow_nan
    t.fit(native,y,sample_weight=len(y)/(5*np.bincount(y,minlength=5)[y]))
    b=LGBMClassifier(**spec['boost'],random_state=seed,n_jobs=2,verbosity=-1)
    b.fit(native,flag,sample_weight=np.where(flag==1,1.,flag.sum()/sum(flag==0)))
    l=make_pipeline(StandardScaler(),LogisticRegression(**spec['logistic'])).fit(dense,flag)
    return dict(recipe='C2',seed=seed,cols=list(x.columns),host_cols=list(h.columns),med=med,hmed=hmed,tree=t,boost=b,linear=l)

def fit(arm,x,h,y,seed,P):
    assert arm in ['C1','C2'] and x.index.equals(y.index)
    m=learn(x,y,'P0prime',seed,P) if arm=='C1' else c2fit(x,h,y,seed)
    m['tree'].n_jobs=1
    return m
def apply_opened(m,x,h=None):
    assert list(x.columns)==m['cols']
    if m['recipe']=='P0prime':return margin(m,x)
    assert m['recipe']=='C2' and x.index.equals(h.index) and list(h.columns)==m['host_cols']
    v=m['med'].transform(x)
    native=np.c_[v,h.to_numpy()]
    dense=np.c_[v,m['hmed'].transform(h)]
    a=m['tree']
    pr=np.zeros((len(v),5))
    pr[:,a.classes_]=a.predict_proba(native)
    et=np.log((pr[:,1]+.005)/(pr[:,[0,2,3,4]].max(axis=1)+.005))
    g=m['boost'].booster_.predict(native,raw_score=True,num_threads=1)
    result=.45*et+.35*g+.20*m['linear'].decision_function(dense)
    assert np.isfinite(result).all()
    return result

def rolling(arm,seed):
    P=setup()
    assert arm in cfg['arm_order'] and seed in cfg['stability']
    if seed!=cfg['trial_seed']:
        d.committed(Path('choice.json'))
        assert d.read(Path('choice.json'))['selected']==arm
    where=Path('rolling')/f'{arm}_{seed}'
    assert not where.exists()
    p,x=frame()
    h=hfeatures(p) if arm=='C2' else None
    caps=capacities(p)
    z=p.loc[p.year.ge(2021),['year','manifest_row','admit','supported']].copy()
    z['score']=np.nan
    inventory=[]
    for yr in cfg['years']:
        a,v,info=split(p,yr)
        ok=v&p.supported&p.admit
        info['capacity']=caps[yr]
        info['scorable']=int(ok.sum())
        if h is not None:
            info['host_z_train']=int(h.loc[a,'host_redshift'].notna().sum())
            info['host_z_test']=int(h.loc[v,'host_redshift'].notna().sum())
        m=fit(arm,x[a],h[a] if h is not None else None,p.kind[a],seed,P)
        scores=apply_opened(m,x[ok],h[ok] if h is not None else None)
        z.loc[p.index[ok],'score']=scores
        inventory.append(info)
        print('Recorded',arm,seed,yr,info['train'],info['test'],info['capacity'],flush=True)
    assert z.score.notna().eq(z.supported&z.admit).all()
    where.mkdir(parents=True)
    z.to_parquet(where/'margins.parquet')
    csv(where/'folds.csv',pd.DataFrame(inventory))
    save(where/'receipt.json',dict(arm=arm,seed=seed,reg=REG,implementation=d.audit['implementation'],
            config=d.sha(Path('S_CONFIG.json')),input_receipt=d.sha(Path('inputs/receipt.json')),
            host_receipt=d.sha(Path('host2020/receipt.json')) if h is not None else None,
            files={f.name:d.sha(f) for f in where.iterdir()},scores=int(z.score.notna().sum()),
            versions=[sklearn.__version__,lightgbm.__version__,joblib.__version__]))
if __name__=='__main__':
    with threadpool_limits(1):
        rolling(sys.argv[1],int(sys.argv[2]))
