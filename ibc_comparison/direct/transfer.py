"""Forecast both later blocks with all inputs and code saved before label join."""
from history import verify
from archive_fit import OUT,HERE,ROOT,pd,np,json,joblib
import auto_infer as api
from auto_data import digest
from threadpoolctl import threadpool_limits
from subtypes import infer,warnings
from guard import protect,apply
from unittest.mock import patch
from datetime import datetime,timezone
from pathlib import Path
import hashlib

def load(name):
    return pd.read_parquet(OUT/f'fit_{name}.parquet')
def lock_files():
    files=[ROOT/'automatic/forecast.json',HERE/'calibration.json',*HERE.glob('*.joblib'),
           *[HERE/(k+'.py') for k in ['transfer','archive_fit','subtypes','rare','guard','history','extra','additional']],
           *OUT.glob('fit_*.parquet'),OUT/'info.parquet',OUT/'photometry.joblib',OUT/'keys.json',OUT/'flow.csv']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}
def infer_arm(c,info,blind):
    m=api.metadata(c,info)
    trials=[load(day) for day in (30,60,90)]
    sed,refit=load('sed'),load('refit')
    x={'free':load('free'),'fixed':load('fixed')}
    if blind:
        m['z']=np.nan
        for t in [*trials,refit]:
            t.loc[:,t.columns.str.startswith('known_')]=np.nan
        use=[k for k in sed if k.startswith('sed_')]
        sed[use]=sed[['blind_'+k[4:] for k in use]].to_numpy()
        x['fixed']=x['free']
    x['plain']=x['fixed']
    for f in [*trials,sed,refit,*x.values()]:assert f.index.equals(m.index)
    saved=[]
    fn=api.stages
    def record(*args):
        r=fn(*args)
        saved.append(r)
        return r
    with patch.object(api,'stages',record):
        q=api.run(c,m,pd.DataFrame(index=m.index),{},{},{},trials,sed,refit,x,compare=True)
    assert len(saved)==1
    r=saved[0]
    ids=list(dict.fromkeys([m.index[0],m.index[-1],*info.index[info.n.le(4)][:2],
                            *m.index[q.automatic][:2],*m.index[q.previous!=q.automatic][:2]]))
    raw=api.Day90().predict({k:c[k] for k in ids},m.loc[ids],compare=True)
    for col in raw:np.testing.assert_allclose(q.loc[ids,col],raw[col],rtol=1.e-7,atol=1.e-8,err_msg=col)
    print('raw checks',len(ids),flush=True)
    if blind:
        decision=protect(q,r)
    else:
        s=infer(x['plain'])
        rival=joblib.load(ROOT/'automatic/rival_2024.joblib').predict(x['plain'])
        decision=apply(q,r,s,rival,json.loads((HERE/'calibration.json').read_text()))
        q=q.join(s.add_prefix('risk_')).join(rival.add_prefix('rival_'))
    return q.join(decision.drop(columns=['automatic','previous']))

def run():
    verify()
    lock=OUT/'predictions.json'
    if lock.exists():raise RuntimeError('Predictions already locked')
    meta=dict(files=lock_files(),predictions={},primary='protected',
              scope='V10 earlier audits, first archived >=5 sigma detection 2025 or first half of 2026. Detections only.')
    info=pd.read_parquet(OUT/'info.parquet')
    c,_=joblib.load(OUT/'photometry.joblib')
    keys=json.loads((OUT/'keys.json').read_text())
    assert list(c)==list(info.index)==list(keys)
    for k in keys:assert keys[k]==hashlib.sha256(c[k].tobytes()+info.loc[k,['ext0','ext1','z']].to_numpy(float).tobytes()).hexdigest()
    for arm in ['assisted','blind']:
        path=OUT/(arm+'.csv')
        result=infer_arm(c,info,arm=='blind')
        result.to_csv(path,index_label='parent')
        meta['predictions'][arm]=digest(path)
        print(arm,len(result),result.automatic.sum(),result.protected.sum(),flush=True)
    assert lock_files()==meta['files']
    meta['time']=datetime.now(timezone.utc).isoformat()
    with lock.open('x') as f:json.dump(meta,f,indent=2)

if __name__=='__main__':
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    with threadpool_limits(limits=1):run()

