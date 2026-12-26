from confirmation.train import samples,C
from ab import *
import lightgbm as lgb,yaml,sys
def transform(arm):
    if arm=='published':
        x=yaml.safe_load((C/'public.yaml').read_bytes())
        return C/'public.txt',np.array(x['normalization_means']),np.array(x['normalization_stddevs']),4
    file,t={'nested':(C/'nested.txt',C/'nested_transform.csv'),'SP':(D/'a_spp/sp.txt',D/'a_spp/transform.csv'),
            'SPcuts':(C/'spcuts.txt',C/'transform.csv')}[arm]
    table=pd.read_csv(t,index_col=0)
    assert table.index.tolist()==read(D/'a_svi/receipt.json')['parameters']
    return file,table['mean'].to_numpy('float32'),table.sd.to_numpy('float32'),1
def draws(par,i):
    loc,scale=par[i]
    if not (np.isfinite(par[i]).all() and min(scale)>0):return None
    x=loc+np.random.default_rng([42,int(i)]).normal(size=(1000,14))*scale
    mask=np.array(read(D/'a_svi/receipt.json')['logged'],bool)
    x[:,mask]=10**x[:,mask]
    x[~np.isfinite(x)]=np.nan
    return x
def stat(x,r):
    if x is None:return np.nan
    t,band,f,e=r.T
    j=(1-band.astype(int))*7
    A,B,G,t0,rt,d,s=[x[:,k+j] for k in range(7)]
    u=np.maximum(t-t0,-50*rt)
    model=A/(1+np.exp(-u/rt))*np.where(u<=G,1-B*u,(1-B*G)*np.exp(np.minimum((G-u)/d,0)))
    return np.nanmedian(np.mean((f-model)**2/(s*s+e*e),axis=1))
def predict(model,mu,sig,ix,mat):
    keep=[k for k,v in mat.items() if v is not None]
    if not keep:return {}
    rows=np.vstack([mat[k] for k in keep])
    ids=np.repeat(keep,[len(mat[k]) for k in keep])
    p=model.predict((rows-mu)/sig,num_threads=5)
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
    return pd.Series(p[:,ix]).groupby(ids).mean().to_dict()
def check_development():
    par=np.load(D/'a_svi/params.npy')
    for arm,table in [('SP',D/'a_spp/chronological.csv'),('SPcuts',C/'cuts_development.csv'),('nested',C/'nested_development.csv')]:
        path,mu,sig,ix=transform(arm)
        model=lgb.Booster(model_file=str(path))
        sub=pd.read_csv(table,float_precision='round_trip').set_index('idx').iloc[::160]
        mat={i:samples(i,'dev')[0] if arm=='nested' else draws(par,i).astype(np.float32) for i in sub.index}
        pred=pd.Series(predict(model,mu,sig,ix,mat))
        print(arm,len(sub),(sub[arm]-pred).abs().max())
        np.testing.assert_allclose(sub[arm],pred,rtol=1e-11,atol=1e-12)
def main(fit):
    verify(C/'prefix')
    sub=pd.read_csv(C/'prefix/quality.csv')
    folder=D/'.temp'/('score_'+fit);folder.mkdir(exist_ok=True)
    if fit=='svi':
        verify(C/'posterior')
        par=np.load(C/'posterior/params.npy')
        df=pd.read_parquet(C/'prefix/lightcurves.parquet')
        g={i:v[['t','band','flux','sigma']].to_numpy() for i,v in df.groupby('idx')}
        models=['SP','SPcuts']
    else:
        assert fit=='nested'
        models=['nested','published']
    loaded={}
    for arm in models:
        p,mu,sig,ix=transform(arm)
        if arm=='published':pinned(p,read(C/'release.json')['booster'])
        loaded[arm]=lgb.Booster(model_file=str(p)),mu,sig,ix
        assert loaded[arm][0].num_feature()==len(mu)
    pieces=[]
    for start in range(0,len(sub),64):
        path=folder/f'{start}.parquet'
        ids=sub.idx.iloc[start:start+64].tolist()
        if not path.exists():
            rows=[];data={n:{} for n in models}
            for i in ids:
                if fit=='svi':
                    x=draws(par,i)
                    with np.errstate(all='ignore'):rows.append(dict(idx=i,chi2=stat(x,g[i])))
                    for a in models:data[a][i]=None if x is None else x.astype(np.float32)
                else:
                    z,y,row=samples(i,'test')
                    rows.append(row)
                    data['nested'][i]=z
                    data['published'][i]=np.delete(y,[0,3],axis=1) if min(sub.blue[i],sub.red[i])>0 else None
            w=pd.DataFrame(rows)
            for arm in models:
                prob=predict(*loaded[arm],data[arm])
                w[arm]=w.idx.map(prob)
            tmp=path.with_suffix('.part')
            w.to_parquet(tmp,index=False);tmp.replace(path)
        rec=pd.read_parquet(path)
        assert rec.idx.tolist()==ids
        pieces.append(rec)
        if start%256==0:print(fit,start,len(sub),flush=True)
    q=pd.concat(pieces,ignore_index=True)
    if fit=='svi':
        q['pass_all']=sub.count_pass&sub.variability_pass&q.chi2.le(1.2)
    out=C/('scores_'+fit);out.mkdir()
    q.to_parquet(out/'probabilities.parquet',index=False)
    seal(out,counts=q[models].count().to_dict(),models={a:digest(transform(a)[0]) for a in models})
    print('locked',fit,q[models].count().to_dict())
if __name__=='__main__':
    if sys.argv[1]=='check':check_development()
    else:main(sys.argv[1])
