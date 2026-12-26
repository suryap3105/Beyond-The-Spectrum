"""Post hoc / exploratory, using only opened training and confirmation projections."""
import pandas as pd,numpy as np,ast,json,hashlib,sys
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
D=Path('../host_dev')
C=D/'confirmation'
T=Path('../tail_physical')
R=Path('../risk_control/run')
O=Path('release/results')
P=json.loads((T/'P_CONFIG.json').read_bytes())
for fn,defs in [('fit.py',['learn','margin']),('common.py',['xpart'])]:
    path=T/'E'/fn
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((D/'a_cv/receipt.json').read_bytes())['gate_e_copy'][fn]
    tr=ast.parse(path.read_bytes())
    tr.body=[b for b in tr.body if isinstance(b,ast.FunctionDef) and b.name in defs]
    exec(compile(tr,str(path),'exec'),globals())
a=pd.read_csv(D/'a_input/roster.csv').query('actual_train')
assert a.manifest_row.tolist()==pd.read_csv(T/'E/fit/free_training.csv').manifest_row.tolist()
ledger=pd.read_csv(D/'audit/class_ledger.csv').loc[a.index]
assert a.parent.equals(ledger.parent)
y=ledger.family.map({'other_Ia':0,'Ibc':1,'IIb':2,'peculiar_Ia':3,'other_II':4}).astype(int).reset_index(drop=True)
q=pd.read_parquet(C/'lock/scores.parquet')
ids=a.parent.tolist()+q.parent.tolist()
nt=len(a)
assert nt==893 and (y==1).sum()==116 and len(q)==2029 and len(ids)==len(set(ids))
def read(f):
    df=pd.read_parquet(R/f,filters=[('parent','in',ids)])
    if 'parent' in df:df=df.set_index('parent')
    return df.loc[ids].reset_index(drop=True)
def shape(v):
    z={}
    for b in [0,1]:
        u=v[v.band==b].sort_values('t')
        if not len(u):continue
        t=u.t.to_numpy();f=u.flux.to_numpy()
        j=f.argmax()
        for k,w in dict(n=len(t),peak=f[j],tpeak=t[j],rise=t[j]-t[0],fall=t[-1]-t[j],
                first=f[0]/f[j],last=f[-1]/f[j],scatter=f.std()/f[j],median=np.median(f)/f[j],
                width=np.ptp(t[f>=.5*f[j]]),pre=sum(t<t[j]),post=sum(t>t[j])).items():z[str(b)+k]=w
    return z
def empirical():
    s=read('features_90.parquet')[['n','span','bands','peak','cadence','max_gap','snr','depth']]
    vs=[]
    for path,idx in [(D/'a_input',a.idx),(C/'prefix',q.idx)]:
        d=pd.read_parquet(path/'lightcurves.parquet',filters=[('idx','in',idx.tolist())])
        g=d.groupby('idx')
        vs.extend([shape(g.get_group(i)) for i in idx])
        start=0 if path==D/'a_input' else nt
        assert np.array_equal(s.n.iloc[start:start+len(idx)],g.size().loc[idx])
    return pd.concat([s,pd.DataFrame(vs).sort_index(axis=1)],axis=1)
bundle=dict(labels=y.to_numpy())
out=q[['idx','year','admit']].copy()
meta={}
def arm(name,x,sup):
    assert len(x)==len(ids)
    if name in ("PR","day14","day30","empirical"):
        bundle[name]=x.to_numpy(dtype=float)
        bundle[name+"_ok"]=sup.to_numpy()
    fit=learn(x.iloc[:nt],y,'P0prime',82037,P)
    mask=sup.iloc[nt:].to_numpy() & q.admit.to_numpy()
    score=np.full(len(q),np.nan)
    score[mask]=margin(fit,x.iloc[nt:].loc[mask])
    if name=='PR':
        print('maximum deviation',np.nanmax(abs(score-q.P0)),flush=True)
        np.testing.assert_allclose(score,q.P0,rtol=1e-8,atol=1e-8,equal_nan=True)
        score=q.P0
    out[name]=score
    meta[name]=dict(features=x.columns.tolist(),p=len(x.columns),training=nt,available_train=int(sup[:nt].sum()),available_test=int(sup[nt:].sum()),rankable=int(mask.sum()))
    print(name,len(x.columns),sup[:nt].sum(),mask.sum(),flush=True)
with threadpool_limits(1):
    x,sup=xpart(read('physical_90.parquet'),'free')
    assert x.shape==(len(ids),94) and sup[:nt].all()
    arm('PR',x,sup)
    arm('empirical',empirical(),sup)
    deps={'clock_offset':{'salt','arn'},'z_gap':{'salt','arn'},'cool_gain':{'cool','arn'},'cool_excess':{'cool','arn'}}
    for hyp in ['salt','arn','plateau','cool']:
        keep=[c for c in x if hyp not in deps.get(c,c.split('_'))]
        arm('no_'+hyp,x[keep],sup)
    for h in [14,30]:
        xf,ok=xpart(read(f'physical_{h}.parquet'),'free')
        assert set(xf)==set(x)
        arm('day'+str(h),xf[x.columns],ok)
np.savez_compressed('release/results/derived.npz',**bundle)
