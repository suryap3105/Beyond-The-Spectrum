"""Post hoc / exploratory. Execute from release/ on released score projections.
With --prepare, read only archived, already-opened confirmation scores and labels.
"""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib
from scipy.stats import spearmanr
C=Path('../../host_dev/confirmation')
O=Path('results')
prep='--prepare' in sys.argv
if prep:
    for folder in ['lock','outcomes']:
        for f,h in json.loads((C/folder/'receipt.json').read_bytes())['files'].items():
            assert hashlib.sha256((C/folder/f).read_bytes()).hexdigest()==h
    q=pd.read_parquet(C/'lock/scores.parquet')
    u=pd.read_parquet(C/'lock/ungated.parquet')
    labels=pd.read_csv(C/'outcomes/labels.csv')
    assert q.parent.equals(labels.parent) and q.parent.equals(u.parent)
    r=pd.read_csv(O/'scores.csv',float_precision='round_trip')
    assert r.idx.equals(q.idx) and r.admit.equals(q.admit) and r.year.equals(q.year)
    r['ibc']=labels.kind.eq(1)
    for j in ['SP','SPcuts','nested','published']:
        r[j]=u[j]
    r['parent']=q.parent
    r.to_csv(O/'opened.csv',index=False)
r=pd.read_csv(O/'opened.csv',float_precision='round_trip')
assert r.ibc.sum()==109 and len(r)==r.parent.nunique()==2029
yes=r.ibc.to_numpy()
def samples(idx,seed):
    rng=np.random.default_rng(seed)
    z=[]
    for yr in [2024,2025,2026]:
        a=idx[r.year.to_numpy()[idx]==yr]
        z.append(np.vstack([a,rng.choice(a,size=(20000,len(a)),replace=True)]).astype('int32'))
    return z
def pick(z,s):
    ps=[]
    for a,m in zip(z,[25,25,12]):
        out=[]
        for i in range(0,len(a),512):
            b=a[i:i+512]
            w=np.nan_to_num(s[b],nan=-np.inf)
            floor=np.partition(w,-m-1,axis=1)[:,-m-1,None]
            top=np.argpartition(w,-m,axis=1)[:,-m:]
            ids=np.take_along_axis(b,top,axis=1)
            ids=np.where(s[ids]>floor,ids,-1)
            ids=np.take_along_axis(ids,np.argsort(-np.where(ids>=0,s[ids],-np.inf),axis=1),axis=1)
            out.append(ids)
        ps.append(np.vstack(out))
    return np.hstack(ps)
def summarize(frame,names,z,ref,tag):
    idx=np.hstack([a[0] for a in z])
    ib=sum(yes[a].sum(axis=1) for a in z)
    result=[]
    for name in names:
        s=frame[name].to_numpy()
        p=pick(z,s)
        if name=='PR' and prep:
            b=np.load(C/'lock/memberships.npz')
            assert np.array_equal(np.hstack(z),b['sample'])
            assert np.array_equal(p,b['P0_25'])
        rev=(p>=0).sum(axis=1)
        tp=((p>=0)&yes[p]).sum(axis=1)
        if name==ref:base=tp
        d=dict(version='post hoc / exploratory',panel=tag,arm=name,reference=ref,n=len(idx),ibc=ib[0],support=np.isfinite(s[idx]).sum(),support_ibc=(np.isfinite(s[idx])&yes[idx]).sum())
        for k,v in dict(tp=tp,reviews=rev,precision=tp/rev,enrichment=tp/rev*len(idx)/ib,delta=tp-base).items():
            d[k]=v[0]
            d[k+'_lo'],d[k+'_hi']=np.nanquantile(v[1:],[.025,.975])
        result.append(d)
        print(tag,name,tp[0],rev[0],flush=True)
    pd.DataFrame(result).to_csv(O/(tag+'.csv'),index=False)
if '--ns' not in sys.argv:
    z=samples(np.arange(len(r)),1472026)
    summarize(r,list(r.columns[3:11])+['SP','SPcuts','nested','published'],z,'PR','sensitivity')
if (O/'ns.csv').exists():
    ns=pd.read_csv(O/'ns.csv',float_precision='round_trip').set_index('idx')
    idx=ns.index.to_numpy()
    j=r.join(ns)
    np.testing.assert_allclose(r.nested.iloc[idx],ns.NS50,atol=1e-10)
    rho=spearmanr(ns.NS50,ns.NS200).statistic
    z=samples(idx,1472029)
    a=np.hstack(z)[1:]
    from scipy.stats import rankdata
    rs=[]
    for b in np.array_split(a,80):
        def normalize(v):
            v=rankdata(v,axis=1)
            v-=v.mean(axis=1,keepdims=True)
            return v/np.linalg.norm(v,axis=1,keepdims=True)
        rs.extend((normalize(j.NS50.to_numpy()[b])*normalize(j.NS200.to_numpy()[b])).sum(axis=1))
    stats=dict(rho=rho,lo=np.quantile(rs,.025),hi=np.quantile(rs,.975),cap200=int((ns.niter>=5000).sum()),warn=int(ns.warn.sum()),cap50=int((q.draws.iloc[idx]>=5050).sum()) if prep else json.loads((O/'diagnostics.json').read_bytes())['cap50'],maxiter=int(ns.niter.max()),median_logzerr=float(ns.logzerr.median()),subset=[int(z0.shape[1]) for z0 in z])
    print(stats)
    (O/'diagnostics.json').write_text(json.dumps(stats,indent=2))
    j.loc[~j.admit,['NS50','NS200']]=np.nan
    summarize(j,['NS50','NS200'],z,'NS50','subset')
