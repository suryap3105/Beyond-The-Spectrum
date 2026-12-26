"""Registered matched arm. Outcome summaries live in a separate stage."""
from ab import *
import spp_bridge as b
from sklearn.utils import check_random_state
import time
def post(a,desc):
    fit=np.load(D/'a_svi/params.npy')
    assert fit.shape==(3688,2,14)
    logged=np.array(desc['logged'],bool)
    n=1000
    samples=np.empty((len(a),n,14),np.float32)
    g=pd.read_parquet(D/'a_input/lightcurves.parquet')
    chi=[]
    with np.errstate(all='ignore'):
        for i,df in g.groupby('idx'):
            loc,scale=fit[i]
            if not (np.isfinite(fit[i]).all() and min(scale)>0):
                samples[i]=np.nan
                chi.append(np.nan)
                continue
            x=loc+np.random.default_rng([42,int(i)]).normal(size=(n,14))*scale
            x[:,logged]=10**x[:,logged]
            x[~np.isfinite(x)]=np.nan
            samples[i]=x
            t,band,f,e=df[['t','band','flux','sigma']].to_numpy().T
            j=(1-band.astype(int))*7
            A,B,G,t0,r,d,s=[x[:,k+j] for k in range(7)]
            u=np.maximum(t-t0,-50*r)
            model=A/(1+np.exp(-u/r))*np.where(u<=G,1-B*u,(1-B*G)*np.exp(np.minimum((G-u)/d,0)))
            chi.append(np.nanmedian(np.mean((f-model)**2/(s*s+e*e),axis=1)))
    cuts=pd.read_csv(D/'a_input/cuts.csv')
    cuts['chi2']=chi
    cuts['fit_pass']=cuts.chi2.le(1.2)
    cuts['pass_all']=cuts.count_pass&cuts.variability_pass&cuts.fit_pass
    return samples,cuts
def train(samples,labels,tr,te,names):
    assert not len(np.intersect1d(tr,te))
    # Sampling with replacement within parents. Nearly uniform representation by physical parent per class.
    rng=np.random.default_rng(42)
    z=labels[tr]
    n=np.bincount(z).max()*5
    ids=np.concatenate([np.resize(rng.permutation(tr[z==k]),n) for k in range(5)])
    rng.shuffle(ids)
    assert set(ids)==set(tr)
    train_x=pd.DataFrame(samples[ids,rng.integers(0,1000,size=len(ids))],columns=names)
    train_y=labels[ids]
    # No validation-based choice, the package disables early stopping in dart.
    clf=b.model()
    clf.train_and_validate((train_x,train_y),(train_x.iloc[:200],train_y[:200]),rng_seed=42)
    assert clf.best_model.n_estimators_==500 and list(clf.best_model.classes_)==list(range(5))
    probs=[]
    for i in range(0,len(te),128):
        ix=te[i:i+128]
        rows=pd.DataFrame(samples[ix].reshape(-1,14),index=np.repeat(ix,1000),columns=names)
        p=clf.evaluate(rows).loc[ix]
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
        probs.append(p[1].to_numpy())
    return clf,np.concatenate(probs),n
def run():
    a,h=before('a_spp.py','spp_bridge.py')
    for name in ['a_input','a_cv']:confirmed(name)
    desc=confirmed('a_svi')
    m=pd.read_csv(D/'a_input/roster.csv')
    sup=pd.read_csv(D/'a_cv/support.csv').supported.to_numpy()
    folds=pd.read_csv(D/'a_cv/cv.csv')
    samples,cuts=post(a,desc)
    y=families(a).to_numpy()
    names=desc['parameters']
    temp=D/'.temp/sp_jobs';temp.mkdir(exist_ok=True)
    t=time.monotonic()
    def job(name,tr,te):
        tag=temp/(name+'.npz')
        if not tag.exists():
            clf,p,n=train(samples,y,tr,te,names)
            if name=='chronological':
                clf.best_model.booster_.save_model(str(temp/'sp.txt'))
                pd.DataFrame(dict(mean=clf.normalization_means,sd=clf.normalization_stddevs)).to_csv(temp/'transform.csv',lineterminator='\n')
            assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            tmp=tag.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,train=tr,test=te,score=p,per_class=n)
            tmp.replace(tag)
        ans=np.load(tag)
        assert np.array_equal(ans['test'],te) and np.array_equal(ans['train'],tr)
        print(name,len(tr),len(te),round(time.monotonic()-t,2),flush=True)
        return ans['score']
    primary=job('chronological',m.index[m.actual_train].to_numpy(),np.arange(924,3688))
    for (name,k),piece in folds.groupby(['cohort','fold']):
        te=piece.idx.to_numpy()
        tr=np.setdiff1d(folds.loc[folds.cohort.eq(name),'idx'],te)
        tr=tr[sup[tr]]
        assert len(tr)==piece.training.iloc[0] and (y[tr]==1).sum()==piece.ibc_train.iloc[0]
        folds.loc[piece.index,'SP']=job(name+str(k),tr,te)
    assert folds.SP.notna().all()
    out=D/'a_spp';out.mkdir()
    for name in ['sp.txt','transform.csv']:(out/name).write_bytes((temp/name).read_bytes())
    write(out/'cv.csv',folds)
    write(out/'chronological.csv',pd.DataFrame(dict(idx=np.arange(924,3688),SP=primary)))
    write(out/'cut_audit.csv',cuts)
    finish(out,training=893,ibc=116,n=2764,modules=b.fingerprints,folds=20,classes=['other_Ia','Ibc','IIb','peculiar_Ia','other_II'])
if __name__=='__main__':run()
