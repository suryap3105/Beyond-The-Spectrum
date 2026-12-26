"""Isolated retrospective programme. Read only the exposed comparison files listed below."""
from pathlib import Path
import sys,os,json,hashlib
import numpy as np,pandas as pd,joblib
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parent
BASE=R.parent
C=BASE/'ibc_comparison'
X=C/'extended'
D=C/'direct'
T=D/'transfer'
A=C/'automatic'
W=R/'run'
W.mkdir(exist_ok=True)
for d in ['sparse','verification','validation','audit']:(BASE/d).mkdir(exist_ok=True)
sys.path.insert(0,str(R/'runtime'))
os.environ['NUMBA_CACHE_DIR']=str(R/'temp')
DAYS=[7,14,30,60,90]
SEED=82037
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
def manifest():
    sources=[C/'physics.py',C/'surfaces.py',C/'response.npz',X/'visits.joblib',X/'objects.csv',C/'early/objects.csv',
             C/'early/detections.joblib',D/'rare_training.csv',D/'events.csv',D/'per_spectrum.csv',D/'template_names.csv',
             D/'shared_metrics.csv',D/'matched.csv',D/'calibration.json',D/'transfer/predictions.json']
    sources+=list(D.glob('*.joblib'))+list(D.glob('*.py'))+list(D.glob('*.md'))+list(C.glob('*.md'))
    sources+=list((D/'rest').glob('*.json'))
    for folder in (T,A):
        sources+=[folder/'info.parquet',folder/'photometry.joblib']
        sources += [folder/f'fit_{day}.parquet' for day in [30,60,90]]
    for day in [14,30,60,90]:
        sources.append(C/f'pivot/{day}_base.parquet')
        if day!=14:sources.append(C/f'precision/z_{day}_base.parquet')
    for folder in ['early','extended','automatic','precision','pivot']:
        sources.extend((C/folder).glob('*.joblib'))
        sources.extend((C/folder).glob('*.csv'))
    sources += [A/'forecast.json',A/'model.json',A/'outcome_audit.json']
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted(set(sources))}
def verify():
    frozen=json.loads((W/'sources.json').read_text())
    assert all(sha(BASE/path)==h for path,h in frozen.items())
    print('Archived files verified',len(frozen),flush=True)
def mjd(s):return (pd.Timestamp(s)-pd.Timestamp('1858-11-17')).days
def date(t):return (pd.Timestamp('1858-11-17')+pd.Timedelta(float(t),unit='D')).strftime('%Y-%m-%d')
def read(p):return pd.read_csv(p,index_col='parent',float_precision='round_trip')
def extra():
    a=read(D/'rare_training.csv')
    a=a[a.start<mjd('2020-01-01')].copy()
    a['survey']='ZTF'
    a['source']='supplemental peculiar'
    a['zp']=27.5
    a['catalog']=a.z
    c={}
    for k,r in a.iterrows():
        d=pd.DataFrame(json.loads((D/'rest'/(r.oid+'.json')).read_text()))
        good=(d.fid.isin([1,2])&d.magpsf.between(10,24)&d.sigmapsf.between(.001,.22)&
          d.isdiffpos.astype(str).str.lower().isin(['1','1.0','t','true'])&d.rb.ge(.5)&~d.dubious.fillna(False).astype(bool))
        d=d[good]
        f=10**(.4*(27.5-d.magpsf))
        v=np.c_[d.mjd,d.fid-1,f,.4*np.log(10)*f*d.sigmapsf]
        v=v[np.lexsort((v[:,3],v[:,0],v[:,1]))]
        v=v[np.r_[True,(np.diff(v[:,1])!=0)|(np.diff(v[:,0])>2/86400)]]
        v=v[(v[:,2]>=5*v[:,3])&(v[:,0]<=r.start+90)]
        v=v[np.argsort(v[:,0],kind='stable')]
        assert len(v)==r.n and abs(v[0,0]-r.start)<1e-6
        c[k]=v
    return a,c
def prepare():
    if not (W/'sources.json').exists():dump(W/'sources.json',manifest())
    else:verify()
    u=read(X/'objects.csv')
    atlas=read(C/'early/objects.csv').query("survey=='ATLAS'").copy()
    supp,vis=extra()
    arr=joblib.load(C/'early/detections.joblib')
    vis.update({k:arr[k] for k in atlas.index})
    vis.update(joblib.load(X/'visits.joblib'))
    arch=pd.read_csv(D/'events.csv',usecols=['parent','arm','oid','period'],index_col='parent').query("arm=='assisted'")
    rows=[u,atlas,supp]
    for folder in (A,T):
        m=pd.read_parquet(folder/'info.parquet')
        m=m[m.index.isin(arch.index)].copy()
        assert m.oid.eq(arch.loc[m.index,'oid']).all()
        m['survey']='ZTF'
        m['source']='ZTF 2024 brokers' if folder==A else 'V10 detections'
        m['catalog']=m.z
        m['zp']=27.5
        rows.append(m)
        arr=joblib.load(folder/'photometry.joblib')[0]
        vis.update({k:arr[k] for k in m.index})
    meta=pd.concat(rows,sort=False)
    assert meta.index.str.lower().is_unique
    assert meta.oid.dropna().is_unique
    valid=meta.dropna(subset=['ra','dec'])
    ra,de=np.deg2rad(valid.ra),np.deg2rad(valid.dec)
    xyz=np.c_[np.cos(ra)*np.cos(de),np.sin(ra)*np.cos(de),np.sin(de)]
    close=cKDTree(xyz).query_pairs(10/206264.806)
    exclude=set(valid.index[i] for pair in close for i in pair)
    print('close pairs',len(close),list(exclude)[:10],flush=True)
    meta['role']='unused'
    t=meta.start
    train=t+90<mjd('2019-11-01')
    inner=(t>=mjd('2019-11-01'))&(t<mjd('2020-01-01'))
    meta.loc[train,'role']='fit'
    meta.loc[inner,'role']='inner'
    meta.loc[~(train|inner)&(t<mjd('2020-01-01')),'role']='refit_only'
    cal=(t>=mjd('2020-04-01'))&(t+90<mjd('2021-01-01'))&meta.source.isin(['core','ATLAS'])
    meta.loc[cal,'role']='calibration'
    meta.loc[meta.index.isin(arch.index),'role']='outer'
    meta.loc[meta.index.isin(exclude),'role']='near_duplicate'
    print(pd.crosstab(meta.role,meta.survey),flush=True)
    meta[['survey','source','role','start']].to_csv(W/'flow.csv',index_label='parent')
    meta=meta[~meta.role.isin(['unused','near_duplicate'])].sort_values('start')
    assert set(meta.index[meta.role.eq('outer')])==set(arch.index)
    epochs=pd.to_datetime(meta.start,unit='D',origin='1858-11-17')
    meta['year']=epochs.dt.year
    meta['block']=np.where(meta.role.eq('outer'),np.where(meta.year<=2023,'2021-23',meta.year.astype(str)),meta.role)
    meta.loc[meta.role.eq('outer'),'label']=None
    for role in ['fit','inner','refit_only','calibration']:
        g=meta[meta.role.eq(role)]
        print(role,g.groupby('survey').family.value_counts().to_dict(),flush=True)
        g.label.to_csv(W/(role+'_truth.csv'),index_label='parent')
    for k,r in meta.iterrows():
        a=vis[k]
        assert abs(a[0,0]-r.start)<1.e-4 and np.ptp(a[:,0])<=90.000001 and np.isfinite(a).all() and (a[:,2:]>0).all(),k
        assert np.all(np.diff(a[:,0])>=0)
    assert meta[meta.role.eq('fit')].start.max()+90<meta[meta.role.eq('inner')].start.min()
    assert meta[meta.role.isin(['fit','inner','refit_only'])].start.max()+90<meta[meta.role.eq('calibration')].start.min()
    assert meta[meta.role.eq('calibration')].start.max()+90<meta[meta.role.eq('outer')].start.min()
    meta[['oid','survey','source','role','block','start','year','catalog','zp','ext0','ext1']].to_parquet(W/'parents.parquet')
    joblib.dump({k:vis[k] for k in meta.index},W/'visits.joblib')
def data():
    return pd.read_parquet(W/'parents.parquet'),joblib.load(W/'visits.joblib')
def truth(roles):
    return pd.concat([read(W/(r+'_truth.csv')).label for r in roles])
def group(v):
    if v in ('SN Ib','SN Ic','SN Ic-BL','SN Ib/c'):return 1
    if v=='SN IIb':return 2
    if v.startswith('SN Ia') and v!='SN Ia' and '91T' not in v:return 3
    if v.startswith('SN Ia'):return 0
    if v.startswith('SN II'):return 4
    raise ValueError(v)
def prefix(a,h):
    return a[a[:,0]-a[0,0]<=h].copy()
if __name__=='__main__':prepare()

