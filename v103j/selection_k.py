"""Separate the impact of sample size and class composition from selection on detectability."""
from base_k import *
from scipy.special import logit
from scipy.optimize import minimize
from sklearn.base import clone
def recalibrate(p,y,mask):
    # Refit offsets to the sparse calibration role only. Cutoffs remain unchanged.
    x=np.log(p.clip(1e-12));u=x[mask];v=y[mask]
    def loss(b):
        pred=softmax(u+b,axis=1)
        return -np.log(pred[np.arange(len(v)),v]).sum()+2*b@b,pred.sum(0)-np.bincount(v,minlength=3)+4*b
    r=minimize(loss,np.zeros(3),jac=True,method='L-BFGS-B')
    assert r.success
    return softmax(x+r.x,axis=1)
def run():
    h,y,sp,ref,z,idx=setup();p=h[sp];t=y[sp];f=p.fold.to_numpy();quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    v=np.load(R/'v102c/results/features.npz');n=len(h)
    X=np.column_stack([v[k][:n] for k in ['observer','measured','anchored','diagnostic']]).astype('f4')
    curves=joblib.load(F.C/'streams.joblib');views=joblib.load(J/'views.joblib');valid=idx['H']>=0
    data=np.full((len(p),121),np.nan,'f4')
    for i,o in enumerate(p.index):
        if valid[i]:data[i]=G.vec(views[o]['H'],curves[o][1],p.at[o,'MWEBV'])[0]
    c=csv('features');a=c[c.arm=='H'].set_index('oid').loc[h.index]
    out={};log=[];base=np.load(D/'base_pred.npz')
    for k in range(5):
        tr,ca,th,ix=roles(h,k);te=p.index.isin(h.index[ix])&valid;cal=p.index.isin(h.index[ca])&valid
        orig=joblib.load(R/f'v104c/results/models/fit{k:02}.joblib')['models'][0]
        m=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
        coef=m['terms'][list(m['keys']).index('conditional'),0,:,0];cut=z['cut'+str(k)]
        groups={'original':tr,'native_repeat':tr[np.isfinite(X[tr,98])]}
        for j0,col in enumerate(['rate_any','rate_strong']):
            sel=tr[a[col].to_numpy()[tr]];name=['measured','signal'][j0];groups['only_'+name]=sel
            pool=[]
            for label in range(3):
                count=sum(y[sel]==label);rng=np.random.default_rng(27190+k*10+label)
                pool.extend(rng.choice(tr[y[tr]==label],size=count,replace=False))
            drop=np.sort(pool);assert np.array_equal(np.bincount(y[sel]),np.bincount(y[drop]))
            groups['random_'+name]=drop
        for name,train in groups.items():
            if name=='original':
                q=z['p'+str(k)][idx['H']]
            else:
                lab=y[train];w=1/np.sqrt(np.bincount(lab)[lab]);w/=w.mean();j0=lab!=1
                model=clone(orig['flat']);b=clone(orig['cond'])
                model.fit(X[train],lab,sample_weight=w)
                b.fit(X[train[j0]],(lab[j0]==2).astype(int),sample_weight=w[j0]/w[j0].mean())
                u=data[valid];v1=model.predict_proba(u)[:,1];v2=(1-v1)*b.predict_proba(u)[:,1]
                core=expit(logit((v1+v2).clip(1e-12,1-1e-12))*coef[0]);r=expit(logit((v2/(v1+v2)).clip(1e-12,1-1e-12))*coef[1])
                q=np.full((len(p),3),1./3);q[valid]=np.c_[1-core,core*(1-r),core*r]
            record(out,name,len(t),te,decide(q[te],cut))
            record(out,name+'_offset',len(t),te,decide(recalibrate(q,t,cal)[te],cut))
            log.append(dict(fold=k,variant=name,train=len(train),Ibc=sum(y[train]==2),sparse_ibc=sum((y[train]==2)&sp[train])))
        print('sample-size controls',k,flush=True)
    for name in ['original','only_signal','only_measured']:
        np.testing.assert_allclose(out[name],base[name],atol=1e-8,equal_nan=True)
    rows=[];eff=[];wt=weights(t);store={}
    for name,q in out.items():
        rows.append(dict(variant=name,**metrics(t,q),**frontier(t,q,f,p.index.to_numpy(str),quota)))
        store[name]=distribution(t,q,wt)
    for name in ['measured','signal']:
        for suffix in ['','_offset']:
            a='only_'+name+suffix
            for b in ['random_'+name+suffix,'original'+suffix]:
                summary(store[a]-store[b],dict(key=a,base=b),eff)
    table(eff,'size_effects');table(log,'size_counts')
    print(table(rows,'size_controls')[['variant','TP','FP','AP','auc_vs_Ia','auc_vs_II']].round(4))
    np.savez_compressed(D/'size_pred.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':run()
