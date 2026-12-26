"""Forecast the 2024 sample before joining any class labels. Verify feature fingerprints."""
from auto_data import OUT,HERE,digest,pd,np,joblib,json,hashlib
from auto_infer import run,metadata,Day90
from threadpoolctl import threadpool_limits
from datetime import datetime,timezone

def inputs():
    info=pd.read_parquet(OUT/'info.parquet')
    visits,limits=joblib.load(OUT/'photometry.joblib')
    keys=json.loads((OUT/'keys.json').read_text())
    assert set(keys)==set(visits)==set(info.index)
    for k,v in visits.items():
        assert keys[k]==hashlib.sha256(v.tobytes()+info.loc[k,['ext0','ext1','z']].to_numpy(float).tobytes()).hexdigest()
    host=pd.read_parquet(OUT/'host.parquet').loc[info.index]
    return info,visits,limits,host

def fit(name):
    return pd.read_parquet(OUT/f'fit_{name}.parquet')
def table(no_z):
    info,c,u,h=inputs()
    m=metadata(c,info)
    trials=[fit(day) for day in (30,60,90)]
    sed=fit('sed')
    refit=fit('refit')
    x={'free':fit('free'),'fixed':fit('fixed')}
    if no_z:
        m['z']=np.nan
        for t in [*trials,refit]:
            t.loc[:,t.columns.str.startswith('known_')]=np.nan
        use=[k for k in sed if k.startswith('sed_')]
        sed[use]=sed[['blind_'+k[4:] for k in use]].to_numpy()
        x['fixed']=x['free']
    x['plain']=x['fixed']
    for f in [*trials,sed,refit,*x.values(),h]:assert f.index.equals(m.index)
    q=run(c,m,h,u,{},{},trials,sed,refit,x,compare=True)
    # Compare independent raw inference in a short, mixed batch.
    keys=list(dict.fromkeys([m.index[0],m.index[-1],*m.index[m.z.isna()][:2],
              *info.index[info.n.le(4)][:2],*m.index[q.automatic][:2],*m.index[q.previous!=q.automatic][:2]]))
    raw=Day90().predict({k:c[k] for k in keys},m.loc[keys],u,host=h.loc[keys],compare=True)
    for col in raw:np.testing.assert_allclose(q.loc[keys,col],raw[col],rtol=1.e-7,atol=1.e-8,err_msg=col)
    # Secondary ablation only. Fitted on events whose 90-day windows finished before 2024.
    rival=joblib.load(OUT/'rival_2024.joblib').predict(x['plain'])
    q['rolling_Ia']=rival.Ia
    q['rolling_IIb']=rival.IIb
    q['rolling']=q.automatic & ~(rival.Ia.gt(0)|rival.IIb.gt(np.log(3)))
    print('External raw replay',len(keys),flush=True)
    return q

def fingerprint():
    files=[p for p in HERE.glob('*.py') if p.name!='auto_eval.py']
    for name in ['pivot','precision','early','extended','automatic']:
        files+=list((HERE/name).glob('*.joblib'))
    files += [OUT/p for p in ['pool.csv','selection.csv','info.parquet','host.parquet','keys.json']]
    files+=list(OUT.glob('fit_*.parquet'))
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(files)}
def main():
    lock=OUT/'forecast.json'
    frozen=OUT/'model.json'
    config=dict(primary='automatic',arms=['assisted','blind'],population='2024 BTS first 5-sigma detection, Ia/II/Ibc',
                files=fingerprint())
    if frozen.exists():
        assert json.loads(frozen.read_text())==config,'Existing freeze differs'
    else:frozen.write_text(json.dumps(config,indent=2))
    if lock.exists():raise RuntimeError('Forecast already finalized')
    evidence={}
    for arm in config['arms']:
        q=table(arm=='blind')
        path=OUT/f'forecast_{arm}.csv'
        q.to_csv(path)
        evidence[arm]=digest(path)
        print('Forecast saved',arm,len(q),flush=True)
    lock.write_text(json.dumps(dict(predictions=evidence,freeze=digest(frozen),
                  created=datetime.now(timezone.utc).isoformat()),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

