"""Retain every training parent and change only how much each class contributes."""
from selection_k import *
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
        train=tr;lab=y[train];j0=lab!=1;count=np.bincount(lab)
        sizes=np.bincount(y[tr[a.rate_strong.to_numpy()[tr]]])
        for name,weights0 in [('original',1/np.sqrt(count[lab])),('signal_mix',np.sqrt(sizes[lab])/count[lab]),('balanced',1/count[lab]),('coverage',1/np.bincount(2*lab+sp[train])[2*lab+sp[train]])]:
                w=weights0/weights0.mean()
                model=clone(orig['flat']);b=clone(orig['cond'])
                model.fit(X[train],lab,sample_weight=w)
                b.fit(X[train[j0]],(lab[j0]==2).astype(int),sample_weight=w[j0]/w[j0].mean())
                u=data[valid];v1=model.predict_proba(u)[:,1];v2=(1-v1)*b.predict_proba(u)[:,1]
                core=expit(logit((v1+v2).clip(1e-12,1-1e-12))*coef[0]);r=expit(logit((v2/(v1+v2)).clip(1e-12,1-1e-12))*coef[1])
                q=np.full((len(p),3),1./3);q[valid]=np.c_[1-core,core*(1-r),core*r]
                record(out,name,len(t),te,decide(q[te],cut))
                record(out,name+'_offset',len(t),te,decide(recalibrate(q,t,cal)[te],cut))
                log.append(dict(fold=k,variant=name,train=len(train),Ibc=sum(y[train]==2),sparse_ibc=sum((y[train]==2)&sp[train])))
        print('weighting',k,flush=True)
    np.testing.assert_allclose(out['original'],base['original'],atol=1e-8,equal_nan=True)
    rows=[];eff=[];wt=weights(t);ctrl=distribution(t,base['original'],wt)
    for name,q in out.items():
        b=ref.copy();b[sp]=q
        rows.append(dict(variant=name,combined_AP=metrics(y,b)['AP'],**metrics(t,q),**frontier(t,q,f,p.index.to_numpy(str),quota)))
        d=distribution(t,q,wt)-ctrl;summary(d,dict(variant=name),eff)
        lo,hi=np.quantile(d[1:,0],[.025,.975]);eff.append(dict(variant=name,endpoint='AP95',level=.95,delta=d[0,0],lo=lo,hi=hi))
    table(eff,'weight_effects')
    print(table(rows,'weighting')[['variant','TP','FP','AP','low','queueTP','needed','auc_vs_II']].round(4))
    np.savez_compressed(D/'weight_pred.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':run()
