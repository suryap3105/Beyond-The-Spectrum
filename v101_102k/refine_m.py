"""Post hoc repair. Kernel choice uses only training-night predictive scores. No deployment."""
from math_m import *
from model_j import adjust
from collections import Counter
params=list(itertools.product((.12,.32,.65,1.),(6.,12.,25.),(.35,.65)))
def gp(a,b,c):
    amp,length,rho=c;s=max(np.max(abs(a[:,2])),1.)*amp
    f=a[:,2];mu=np.median(f) if amp<1 else np.median(f)/2
    k=kernel(a,a,s,length,rho)+np.diag(a[:,3]**2+1e-9*s*s)
    m=kernel(b,a,s,length,rho);u=np.linalg.solve(k,m.T).T
    C=kernel(b,b,s,length,rho)-u@m.T
    return mu+u@(f-mu),.5*(C+C.T)+1.e-8*s*s*np.eye(len(b))
def losses(views):
    z=np.full((len(views),len(params),4),np.nan)
    for i,v in enumerate(views):
        before=np.floor(v[:,0])<np.floor(v[-1,0])
        if sum(before)<2:continue
        a=v[before];b=v[~before]
        for j0,c in enumerate(params):
            mu,cov=gp(a,b,c);var=np.diag(cov)+b[:,3]**2;score=abs((b[:,2]-mu)/np.sqrt(var))
            z[i,j0]=[np.mean(.5*(np.log(var)+score**2)),np.mean(score<=1),np.mean(score<=1.96),np.mean(abs(mu-b[:,2])/np.max(abs(a[:,2])))]
    return z
def main():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];m=len(p)
    hist=joblib.load(J/'views.joblib');views=[hist[o]['H'] for o in h.index];dust=h.MWEBV.to_numpy()
    X=np.stack([represent(a,e) for a,e in zip(views,dust)])
    Z=losses(views);baseline=np.load(J/'frozen.npz');ix=j.csv('visits');ix=ix[ix.arm=='H'].set_index('oid').loc[p.index].idx.to_numpy()
    ok=ix>=0;print('computed kernel losses',Z.shape,flush=True)
    dense=np.load(R/'v104f_graph/cut_inputs.npz')
    fit=[];out={};kernelchecks=[];trace=[];ncounts=[]
    for k in range(5):
        tr,ca,th,te=roles(h,k);f=str(k);cal=p.index.isin(h.index[ca])&ok;test=p.index.isin(h.index[te])&ok;thr=p.index.isin(h.index[th])&ok
        # Forecasting calibration weights are selected at the parent level with equal sparse/dense importance.
        cost=np.mean([np.nanmean(Z[u,:,0],axis=0) for u in (tr[sp[tr]],tr[~sp[tr]])],axis=0)
        choice=int(np.argmin(cost));opt=params[choice]
        for i in te[sp[te]]:
            if not np.isfinite(Z[i,choice,0]):continue
            for tag,j0 in [('initial',params.index((1.,12.,.65))),('refit',choice)]:
                kernelchecks.append(dict(fold=k,oid=h.index[i],method=tag,Ibc=y[i]==2,scale=params[j0][0],length=params[j0][1],rho=params[j0][2],**dict(zip(['nll','one','two','mae'],Z[i,j0]))))
        old=baseline['p'+f][np.maximum(0,ix)];cut=baseline['cut'+f]
        tx=encode(X,tr);u=tx(X[tr]);lab=y[tr];diff,near=allocation(lab,u)
        # Covariate strata measure observable coverage only. Target stratum frequencies come from sparse training parents.
        bins=(X[tr,0]>=5)*4+(X[tr,20]>0)*2+np.isfinite(X[tr,23])
        present=np.bincount(bins,minlength=8)
        desired=np.bincount(bins[sp[tr]],minlength=8)
        weight=((desired+5)/(sum(desired)+40))/((present+5)/(len(tr)+40))
        hardness=(.25+diff*(1.25-diff))*np.clip(weight[bins],.3,3.)
        post={};seed=71
        for mode in ['natural','random','adasyn','adaptive','refit','match_copy','match','match_weather']:
            rng=np.random.default_rng(seed+10000*k)
            idx=samples(lab,hardness if mode.startswith('match') else diff,mode,rng) if mode!='natural' else np.array([],int)
            if mode in ('natural','random','match_copy'):syn=u[idx]
            elif mode=='adasyn':
                b=near[idx,rng.integers(5,size=len(idx))]
                syn=u[idx]+rng.random((len(idx),1))*(u[b]-u[idx])
            else:
                rows=[]
                for i in tr[idx]:
                    original=mode=='adaptive';a=views[i]
                    if (i,original) not in post:
                        mu,C=posterior(a,a) if original else gp(a,a,opt)
                        post[i,original]=mu,np.linalg.cholesky(C)
                    v=draw(a,post[i,original],rng,'weather' if mode.endswith('weather') else 'gp')
                    rows.append(represent(v,dust[i]))
                syn=tx(np.array(rows))
            trace.extend(dict(fold=k,mode=mode,oid=h.index[tr[i]],n=n) for i,n in Counter(idx.tolist()).items())
            aug=np.r_[u,syn];Y=np.r_[lab,lab[idx]]
            if mode!='natural':assert np.ptp(np.bincount(Y))==0
            for j0 in range(3):
                ncounts.append(dict(fold=k,mode=mode,label=j0,n=sum(Y==j0),orig=sum(lab==j0),mean_n=np.mean(X[tr[np.r_[np.arange(len(tr)),idx][Y==j0]],0])))
            md=ExtraTreesClassifier(n_estimators=128,random_state=seed+137*k,n_jobs=1,min_samples_leaf=6).fit(aug,Y)
            prob=md.predict_proba(tx(X[sp]));target=np.bincount(y[tr[sp[tr]]])/sum(sp[tr])
            q,_=calibration(prob,t,cal,target/(np.bincount(Y)/len(Y)))
            mix,beta=pool(old,q,t,cal)
            # Binary evidence relative to Ia and II. Focus calibration on the extra log odds, retaining H's scale.
            score=[]
            for j0 in range(2):
                log=np.log((prob[:,2]+.01)/(prob[:,j0]+.01));center=log[cal].mean();sd=max(.1,log[cal].std())
                score.append(((log-center)/sd).clip(-3,3))
            s=np.array(score).T
            b=adjust(old,s,t,cal)
            v=np.log(old.clip(1e-12));v[:,:2]-=s*b;res=softmax(v,axis=1) if b else old
            for name,pr in [('pool',mix),('residual',res)]:
                dd=dense['id'+f];assert set(dd)==set(th[~sp[th]])
                newcut=F.cutoff(np.r_[t[thr],y[dd]],np.r_[pr[thr,2],dense['dense'+f][:,2]])
                for op,value in [('fixed',cut),('pooled',newcut)]:
                    label=f'{name}_{mode}_{op}';record(out,label,m,test,decide(pr[test],value))
                fit.append(dict(fold=k,mode=mode,model=name,strength=beta if name=='pool' else b,old=cut,pooled=newcut))
        print(k,opt,flush=True)
    old=np.load(D/'augmented.npz')
    for name in ('adaptive','adasyn','natural','random'):
        np.testing.assert_allclose(out[f'pool_{name}_fixed'],old[f'pool_{name}_71'],equal_nan=True,atol=1.e-8)
    table(fit,'refit');table(kernelchecks,'kernels');table(trace,'refit_parents');table(ncounts,'refit_counts')
    np.savez_compressed(D/'refined.npz',ids=p.index.to_numpy(str),**out)
if __name__=='__main__':main()
