"""Post-hoc repeat of the unexpected small random-control result. No model chosen by test rank."""
from selection_k import *
REPS=12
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
        sel=tr[a.rate_strong.to_numpy()[tr]]
        nt=np.bincount(y[sel]);total=len(sel)
        # Two fixed designs isolate the effect of the label mix from the subset size.
        common=np.bincount(y[tr]);native=np.rint(total*common/len(tr)).astype(int)
        native[0]+=total-native.sum()
        for tag,counts in [('signal_mix',nt),('native_mix',native)]:
            banks=[]
            assert min(counts)>0 and sum(counts)==total
            for r in range(REPS):
                pool=[]
                for label in range(3):
                    rng=np.random.default_rng(27190+k*10+label+r*1000)
                    pool.extend(rng.choice(tr[y[tr]==label],size=counts[label],replace=False))
                train=np.sort(pool);assert np.array_equal(np.bincount(y[train]),counts)
                lab=y[train];w=1/np.sqrt(np.bincount(lab)[lab]);w/=w.mean();j0=lab!=1
                model=clone(orig['flat']);b=clone(orig['cond'])
                model.fit(X[train],lab,sample_weight=w)
                b.fit(X[train[j0]],(lab[j0]==2).astype(int),sample_weight=w[j0]/w[j0].mean())
                u=data[valid];v1=model.predict_proba(u)[:,1];v2=(1-v1)*b.predict_proba(u)[:,1]
                core=expit(logit((v1+v2).clip(1e-12,1-1e-12))*coef[0]);ratio=expit(logit((v2/(v1+v2)).clip(1e-12,1-1e-12))*coef[1])
                q=np.full((len(p),3),1./3);q[valid]=np.c_[1-core,core*(1-ratio),core*ratio]
                banks.append(q)
                log.extend(dict(fold=k,group=tag,rep=r,oid=h.index[j]) for j in train)
                record(out,tag+str(r),len(t),te,decide(q[te],cut))
                record(out,tag+str(r)+'_offset',len(t),te,decide(recalibrate(q,t,cal)[te],cut))
            q=np.mean(banks,axis=0)
            record(out,tag+'_mean',len(t),te,decide(q[te],cut))
            record(out,tag+'_mean_offset',len(t),te,decide(recalibrate(q,t,cal)[te],cut))
        print('repeats',k,flush=True)
    sizes=np.load(D/'size_pred.npz')
    for extra in ['','_offset']:np.testing.assert_allclose(out['signal_mix0'+extra],sizes['random_signal'+extra],equal_nan=True,atol=1.e-8)
    table(log,'bag_members');rows=[];eff=[];wt=weights(t);ctrl=distribution(t,base['original'],wt)
    for name,w in out.items():
        dst=ref.copy();dst[sp]=w;mc=metrics(y,dst)
        rows.append(dict(name=name,group=name.split('mix')[0]+'mix',ensemble='mean' in name,offset='offset' in name,combined_AP=mc['AP'],combined_pass=mc['passes'],**metrics(t,w),**frontier(t,w,f,p.index.to_numpy(str),quota)))
        if 'mean' in name:
            d=distribution(t,w,wt)-ctrl;summary(d,dict(name=name),eff)
            lo,hi=np.quantile(d[1:,0],[.025,.975]);eff.append(dict(name=name,endpoint='AP95',level=.95,delta=d[0,0],lo=lo,hi=hi))
    table(eff,'bag_effects');np.savez_compressed(D/'bags.npz',ids=p.index.to_numpy(str),**out)
    r=table(rows,'bags')
    print(r[~r.ensemble].groupby(['group','offset']).AP.agg(['min','median','max']))
    print(r[r.ensemble][['name','TP','FP','AP','low','queueTP','needed']])
if __name__=='__main__':run()
