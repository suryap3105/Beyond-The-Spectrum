"""Resampling ablation with exact counts, per-parent attribution, disjoint outer roles."""
from math_m import *
from collections import Counter
def run():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];m=len(t);hist=joblib.load(J/'views.joblib')
    views=[hist[o]['H'] for o in h.index];dust=h.MWEBV.to_numpy()
    X=np.stack([represent(a,e) for a,e in zip(views,dust)])
    baseline=np.load(J/'frozen.npz');ix=j.csv('visits');ix=ix[ix.arm=='H'].set_index('oid').loc[p.index].idx.to_numpy()
    ok=ix>=0
    logs=[];out={};trace=[];fits=[];realism=[];predcheck=[]
    for k in range(5):
        tr,ca,th,te=roles(h,k);train=tr
        assert len(set(np.r_[tr,ca,th,te]))==sum(map(len,[tr,ca,th,te]))
        cal=p.index.isin(h.index[ca])&ok;test=p.index.isin(h.index[te])&ok
        old=baseline['p'+str(k)][np.maximum(0,ix)];cut=baseline['cut'+str(k)]
        trans=encode(X,train);u=trans(X[train]);lab=y[train];evalx=trans(X[sp])
        diff,near=allocation(lab,u)
        native=np.bincount(lab);target=np.bincount(y[tr[sp[tr]]],minlength=3).astype(float)
        assert min(target)>0
        # Test last-night prediction independently. No tuning or resampling with these objects.
        for i in te[sp[te]]:
            a=views[i];g=np.floor(a[:,0]);before=g<g[-1]
            if sum(before)<2:continue
            b=a[~before];mu,C=posterior(a[before],b)
            for j0,zz in enumerate((b[:,2]-mu)/np.sqrt(np.diag(C)+b[:,3]**2)):
                predcheck.append(dict(oid=h.index[i],fold=k,band=int(b[j0,1]),z=zz,Ibc=y[i]==2))
        post={}
        for seed in [71,211,419]:
            modes=['natural','weighted','random','adasyn','gp','adaptive','weather'] if seed!=71 else ['natural','weighted','random','adaptive_copy','smote','adasyn','jitter','gp','adaptive','weather','moderate','half','stress']
            for mode in modes:
                rng=np.random.default_rng(seed+10000*k)
                idx=samples(lab,diff,mode,rng) if mode not in ('natural','weighted') else np.array([],int)
                partner=np.full(len(idx),-1);bad=np.zeros(len(idx),bool)
                if mode in ('smote','adasyn'):
                    partner=near[idx,rng.integers(5,size=len(idx))]
                    ratio=rng.random((len(idx),1))
                    synth=u[idx]+ratio*(u[partner]-u[idx])
                    bad=(np.any(X[train[idx],:4]!=X[train[partner],:4],axis=1)|
                         (X[train[idx],20]!=X[train[partner],20])|np.any(np.isnan(X[train[idx]])!=np.isnan(X[train[partner]]),axis=1))
                elif mode in ('natural','weighted','random','adaptive_copy'):
                    synth=u[idx]
                else:
                    gen=[];dropped=0
                    for i in train[idx]:
                        stress=mode=='stress';a=views[i]
                        if (i,stress) not in post:
                            mu,C=posterior(a,a,*((6.,.35) if stress else (12.,.65)))
                            post[i,stress]=mu,np.linalg.cholesky(C)
                        b=draw(a,post[i,stress],rng,mode)
                        assert np.array_equal(b[0],a[0]) and np.isfinite(b).all() and min(b[:,3])>0
                        assert len(b)<=len(a) and set(zip(b[:,0],b[:,1]))<=set(zip(a[:,0],a[:,1]))
                        gen.append(represent(b,dust[i]));dropped+=len(a)-len(b)
                    gen=np.array(gen);synth=trans(gen)
                    for c in (1,2):
                        for tag,A in [('parent',X[train[idx[lab[idx]==c]]]),('synthetic',gen[lab[idx]==c])]:
                            realism.append(dict(fold=k,seed=seed,mode=mode,label=c,view=tag,n=len(A),nobs=A[:,0].mean(),median_snr=np.median(A[:,5]),color=np.isfinite(A[:,21]).mean(),rate=np.isfinite(A[:,23]).mean(),drop_total=dropped if tag=='synthetic' else 0))
                aug=np.r_[u,synth];Y=np.r_[lab,lab[idx]];counts=np.bincount(Y)
                if len(idx) and mode!='half':assert np.ptp(counts)==0
                if len(idx):
                    assert np.isin(train[idx],tr).all() and not np.isin(train[idx],np.r_[ca,th,te]).any()
                    if (partner>=0).any():assert np.all(lab[idx]==lab[partner])
                mult=1+np.bincount(idx,minlength=len(tr))
                paircounts=Counter(zip(idx.tolist(),partner.tolist()))
                trace.extend(dict(fold=k,seed=seed,mode=mode,oid=h.index[tr[i]],partner=h.index[tr[b]] if b>=0 else '',count=n) for (i,b),n in paircounts.items())
                for c in range(3):
                    a=mult[lab==c]
                    logs.append(dict(fold=k,seed=seed,mode=mode,label=c,parents=native[c],after=counts[c],ess=a.sum()**2/(a@a),max_copies=max(a),hardness=diff[lab==c].mean(),artifact=sum(bad&(lab[idx]==c))))
                model=ExtraTreesClassifier(n_estimators=128,random_state=seed+137*k,n_jobs=1,min_samples_leaf=6,class_weight='balanced' if mode=='weighted' else None).fit(aug,Y)
                r=model.predict_proba(evalx)
                eff=np.ones(3)/3 if mode=='weighted' else counts/counts.sum()
                corrected,params=calibration(r,t,cal,(target/target.sum())/eff)
                blend,b=pool(old,corrected,t,cal)
                fits.append(dict(fold=k,mode=mode,seed=seed,beta=b,temperature_inverse=params[0],II_offset=params[1],Ibc_offset=params[2]))
                for name,score in [('flat',corrected),('pool',blend)]+([('raw',r)] if seed==71 else []):
                    record(out,f'{name}_{mode}_{seed}',m,test,decide(score[test],cut))
            print(k,seed,len(out),flush=True)
        for u0,label in [(logs,'resampling'),(trace,'parents'),(fits,'calibration'),(realism,'realism'),(predcheck,'forecast')]:table(u0,label)
        np.savez_compressed(D/'augmented.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':
    run()
