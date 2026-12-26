"""Exploratory referral sensitivity, conditioned on frozen alerts. No model selection."""
from policy_l import *
from scipy.special import entr
def run():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];m=len(p);f=p.fold.to_numpy();ids=p.index.to_numpy(str)
    Q=np.load(D/'pred.npz');fixed=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    prop=np.diff(np.floor(np.r_[0,np.cumsum(np.bincount(f))]*21/m+.5).astype(int))
    steps=4000;draws=[];results=[]
    for arm in ARMS:
        w=Q[arm+'__control'];eligible=(w[:,3]>=0)&(w[:,3]!=2)
        rng=np.random.default_rng(104218)
        rank={'prob':w[:,2],'entropy':entr(w[:,:3]).sum(1)}
        totals={k:{a:np.zeros(steps+1,int) for a in rank} for k in ('fixed','prop')}
        for k in range(5):
            u=np.flatnonzero((f==k)&eligible);n=len(u)
            reps=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),size=steps).astype(np.int32)])
            for method,score in rank.items():
                order=np.lexsort((ids[u],-score[u]));truth=(t[u[order]]==2)
                cumulative=np.cumsum(reps[:,order],axis=1,dtype=np.int32)
                for policy,allocation in [('fixed',fixed),('prop',prop)]:
                    slots=allocation[k]
                    chosen=np.diff(np.minimum(cumulative,slots),axis=1,prepend=0)
                    assert np.all(chosen.sum(1)==slots)
                    ntrue=chosen@truth
                    totals[policy][method]+=ntrue
                    draws.append(dict(arm=arm,policy=policy,fold=k,method=method,eligible=len(u),slots=slots,hits=ntrue[0]))
        for policy,dist in totals.items():
            delta=dist['entropy']-dist['prob']
            lo,hi=np.quantile(delta[1:],[.025,.975])
            results.append(dict(arm=arm,policy=policy,prob=dist['prob'][0],entropy=dist['entropy'][0],difference=delta[0],lower=lo,upper=hi,replicates=steps))
    table(draws,'referral_folds');x=table(results,'referral_robustness')
    r=csv('additional_review');r=r[(r.model=='control')&(r.excluded=='after_control')].set_index('method')
    assert x.iloc[0].prob==r.at['p_Ibc','unalerted'] and x.iloc[0].entropy==r.at['entropy','unalerted']
    print(x.to_string(index=False))
if __name__=='__main__':run()
