"""Unchanged released classifier. Run in the historical Superphot+ environment."""
from go_common import *
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import yaml
from scipy.special import ndtr,ndtri
from dynesty import NestedSampler
from importlib.metadata import version
L=Q/'published'
DEC=Q/'compatibility'
D=Q/'extraction'
prior=H/'.temp/compat/superphot_plus/surveys/ztf.yaml'
def process(i,x):
    out=L/f'{i}.npz'
    assert not out.exists()
    env=dict(np=np,ndtr=ndtr,ndtri=ndtri,time=time,yaml=yaml,NestedSampler=NestedSampler)
    def path(k):
        assert k=='.temp/compat/superphot_plus/surveys/ztf.yaml'
        return prior
    env['Path']=path
    fit=functions(C/'nested.py',['fit'],env)['fit']
    try:
        j,y,r=fit((int(i),x))
        assert j==i
        if not (len(y) and y.ndim==2 and y.shape[1]==14 and np.isfinite(y).all()):raise ValueError('nonfinite samples')
        message='ok'
    except (ValueError,RuntimeError,ZeroDivisionError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
        message=type(e).__name__+': '+str(e)[:200]
        y=np.empty((0,14))
        r=dict(n=len(x),draws=0,calls=-1,seconds=-1)
    tmp=out.with_suffix('.part')
    with tmp.open('xb') as f:np.savez_compressed(f,y=y,idx=i,message=message,**r)
    tmp.rename(out)
    return i,message
def classifier():
    import lightgbm as lgb
    mu=read_yaml=yaml.safe_load((C/'public.yaml').read_bytes())
    model=lgb.Booster(model_file=str(C/'public.txt'))
    u,s=(np.array(mu['normalization_'+k]) for k in ['means','stddevs'])
    assert len(s)==len(u)==model.num_feature()==12 and (s>0).all() and model.num_model_per_iteration()==5
    assert version('dynesty')=='2.1.5' and version('lightgbm')=='4.6.0'
    return model,u,s
def inputs():
    import pandas as pd
    p=pd.read_parquet(A/'support.parquet')
    ad=pd.read_parquet(A/'admission.parquet')
    assert p.index.equals(ad.index) and p.index.tolist()==manifest()[0]
    p['admit']=ad.admit
    return p
def decide():
    import pandas as pd
    frozen()
    d=verify(D)
    assert verify(A)['rates_pass']
    model,u,s=classifier()
    p=inputs()
    prep=functions(C/'prefixes.py',['prep'],dict(np=np))['prep']
    v=pd.read_parquet(D/'detections.parquet')
    sub=p.reset_index().set_index('idx')
    rows=[]
    for i,g in v.groupby('idx'):
        r=sub.loc[i]
        if not r.admit or r.bands!=2:continue
        a,checks,peak,_=prep(g[['mjd','band','flux','sigma']].to_numpy(float),r,int(i))
        assert min(checks[1:3])>0 and np.isfinite(a).all() and abs(peak-r.peak)<1e-6
        rows.append(a)
    DEC.mkdir()
    df=pd.DataFrame(np.vstack(rows) if rows else np.empty((0,5)),columns=['idx','t','band','flux','sigma']).astype({'idx':'int32','band':'int32'})
    df.to_parquet(DEC/'prepared.parquet',index=False)
    assert df.idx.nunique()==len(rows)==int((p.admit&p.bands.eq(2)).sum())
    info=dict(compatible=bool(rows),labels=False,n=len(p),admitted=int(p.admit.sum()),both_bands=int(p.bands.eq(2).sum()),
              eligible=len(rows),missing_band_among_admitted=int((p.admit&p.bands.lt(2)).sum()),
              version=version('dynesty'),numpy=np.__version__,scipy=version('scipy'),booster=sha(C/'public.txt'),
              prior=sha(prior),lightgbm=version('lightgbm'),decision='Released booster, normalized 12 coordinates, ZTF two-band prep and original prior verified. All equal-weight posterior draws, class 4. No quality veto.' if rows else 'No eligible two-band inputs')
    print(json.dumps(info,indent=2))
    seal(DEC,**info)
def score():
    import pandas as pd
    frozen()
    assert verify(A)['rates_pass']
    decision=verify(DEC)
    assert not W.exists() and not (L/'receipt.json').exists()
    p=inputs()
    model,u,s=classifier()
    table=pd.read_parquet(DEC/'prepared.parquet')
    if not L.exists():
        L.mkdir()
        save(L/'start.json',dict(**stamp(),decision=sha(DEC/'receipt.json')))
    assert read(L/'start.json')['decision']==sha(DEC/'receipt.json')
    jobs={int(i):a[['t','band','flux','sigma']].to_numpy(float) for i,a in table.groupby('idx')}
    assert len(jobs)==decision['eligible']
    todo=[i for i in jobs if not (L/f'{i}.npz').exists()]
    print('Eligible',len(jobs),'remaining',len(todo),flush=True)
    t0=time.monotonic()
    if todo:
        with ProcessPoolExecutor(9) as pool:
            tasks=[pool.submit(process,i,jobs[i]) for i in todo]
            for j,t in enumerate(as_completed(tasks)):
                i,msg=t.result()
                if j%50==0 or msg!='ok':print(j+1,len(todo),round(time.monotonic()-t0,1),msg,flush=True)
    ledger=p[['idx','admit','bands']].copy()
    ledger['reason']=np.where(~p.admit,'gate','missing_band')
    ledger['published']=np.nan
    pred=functions(C/'sp_score.py',['predict'],{'np':np,'pd':pd})['predict']
    for start in range(0,len(p),64):
        keys=ledger.index[start:start+64]
        fn=L/f'batch_{start}.parquet'
        if not fn.exists():
            mat={}
            sub=ledger.loc[keys].copy()
            for k in keys:
                i=int(ledger.at[k,'idx'])
                if i not in jobs:continue
                with np.load(L/f'{i}.npz') as z:
                    assert int(z['idx'])==i and int(z['n'])==len(jobs[i])
                    sub.at[k,'reason']=str(z['message'])
                    sub.at[k,'draws']=int(z['draws'])
                    sub.at[k,'calls']=int(z['calls'])
                    if str(z['message'])=='ok':mat[i]=np.delete(z['y'],[0,3],axis=1)
            probs=pred(model,u,s,4,mat)
            sub['published']=sub.idx.map(probs).astype(float)
            sub.loc[sub.reason.eq('ok')&~np.isfinite(sub.published),'reason']='nonfinite'
            sub.to_parquet(fn)
    out=pd.concat([pd.read_parquet(L/f'batch_{j}.parquet') for j in range(0,len(p),64)])
    assert out.index.equals(p.index) and np.isfinite(out.published).equals(out.reason.eq('ok'))
    assert out.published.dropna().between(0,1).all()
    out.to_parquet(L/'scores.parquet')
    seal(L,labels=False,n=len(p),scores=int(out.published.notna().sum()),decision=sha(DEC/'receipt.json'))
    print(out.reason.value_counts().to_string())
if __name__=='__main__':
    {'decide':decide,'score':score}[sys.argv[1]]()
