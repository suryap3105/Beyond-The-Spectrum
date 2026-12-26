"""Exploratory, after the locked study. Zero extra evidence if the color rate is absent."""
from model_j import *
from scipy.special import logsumexp
from scipy.optimize import minimize
from analyze_j import frontier
def design(x,phase=True):
    # Average over the estimated phase spread and an independent range of time dilations.
    a,b=np.polynomial.hermite.hermgauss(7)
    t=x.phase.to_numpy()[:,None]+x.gap.to_numpy()[:,None]/2
    t=t+np.sqrt(2)*x.phase_sd.to_numpy()[:,None]*a
    u=np.array([1.01,1.04,1.07,1.10,1.13])[None,None,:]
    weights=np.log(np.broadcast_to(b[None,:,None]/np.sqrt(np.pi)/5,(1,7,5))).reshape(1,-1)
    time=t[:,:,None]/u
    phi=np.stack([np.ones_like(time),np.tanh(time/12),np.exp(-.5*((time-10)/8)**2)],axis=-1)
    phi=phi/u[:,:,:,None]
    if not phase:phi=phi[:,:,:,:1]
    return phi.reshape(len(x),-1,phi.shape[-1]),weights,(1/u**2).repeat(7,axis=1).reshape(1,-1)
def model(x,y,tr,phase):
    observed=np.isfinite(x.dc)&np.isfinite(x.err_dc)
    j=np.flatnonzero(observed);a=x.iloc[j]
    xx,w,scale=design(a,phase);r=a.dc.to_numpy()[:,None];e=a.err_dc.to_numpy()[:,None]
    n=xx.shape[2];results=[];coef=[]
    for k in range(3):
        use=np.isin(j,tr[y[tr]==k])
        def ll(q,sub):
            var=e[sub]**2+scale*np.exp(2*q[-1])
            delta=r[sub]-xx[sub]@q[:-1]
            return logsumexp(w-.5*(np.log(var)+delta**2/var),axis=1)
        def fn(q):return -ll(q,use).sum()+.5*np.sum((q[:-1]/.045)**2)+.5*((q[-1]-np.log(.025))/.8)**2
        res=minimize(fn,np.r_[np.zeros(n),np.log(.025)],method='L-BFGS-B',bounds=[(-.15,.15)]*n+[(np.log(.004),np.log(.2))])
        assert res.success
        coef.append(dict(label=k,n=use.sum(),scatter=np.exp(res.x[-1]),basis=' '.join(map(str,res.x[:-1]))))
        results.append(ll(res.x,slice(None)))
    v=np.column_stack(results);s=np.zeros((len(x),2))
    s[j]=np.clip(v[:,2:]-v[:,:2],-2.5,2.5)
    assert np.all(s[~observed]==0)
    return s,coef
def run():
    lock();h,y,sp,ref=load();t=y[sp];p=h[sp];a=csv('colors');v=csv('visits')
    z=np.load(D/'frozen.npz');old=np.load(D/'pred.npz')
    arms=['H','pair','mono','day1','day3','direct','noise','thin_g','thin_r']
    x=pd.concat([a[a.arm=='H'].set_index('oid').loc[h.index]]+[a[a.arm==arm].set_index('oid').loc[p.index] for arm in arms],ignore_index=True)
    out={};coefs=[];weights0=weights(t);eff=[];results=[];f=p.fold.to_numpy()
    quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    for phase in [False,True]:
        for k in range(5):
            tr,ca,_,ix=roles(h,k);s,b=model(x,y,tr,phase)
            for j,arm in enumerate(arms):
                g=s[len(h)+j*len(p):len(h)+(j+1)*len(p)]
                idx=v[v.arm==arm].set_index('oid').loc[p.index].idx.to_numpy()
                prob=z['p'+str(k)][idx]
                if arm=='H':
                    beta=adjust(prob,g,t,p.index.isin(h.index[ca])&(idx>=0))
                    coefs.extend(dict(fold=k,phase=phase,beta=beta,**q) for q in b)
                logit=np.log(prob.clip(1e-12));logit[:,:2]-=beta*g
                new=softmax(logit,axis=1)
                same=(g==0).all(1);new[same]=prob[same]
                ok=(f==k)&(idx>=0)
                key=arm+'__'+str(phase)
                out.setdefault(key,np.tile([np.nan]*3+[-1],(len(t),1)))[ok]=decide(new[ok],z['cut'+str(k)])
    table(coefs,'rate_coefficients')
    for key,w in out.items():
        arm=key.split('__')[0];baseline=old[arm+'__base']
        absent=a[a.arm==arm].set_index('oid').loc[p.index].dc.isna().to_numpy()
        np.testing.assert_allclose(w[absent],baseline[absent],atol=1e-8,equal_nan=True)
        delta=distribution(t,w,weights0)-distribution(t,baseline,weights0)
        summary(delta,dict(key=key),eff);lo,hi=np.quantile(delta[1:,0],[.025,.975])
        dst=ref.copy();dst[sp]=w
        results.append(dict(key=key,active=sum(~absent),dAP=delta[0,0],lo=lo,hi=hi,combined_pass=metrics(y,dst)['passes'],**metrics(t,w),**frontier(t,w,f,p.index.to_numpy(str),quota)))
    table(eff,'rate_effects');np.savez_compressed(D/'rate_pred.npz',ids=p.index.to_numpy(str),**out)
    print(table(results,'rate_likelihood')[['key','dAP','lo','hi','AP','TP','FP','queueTP']].round(5).to_string(index=False))
if __name__=='__main__':run()
