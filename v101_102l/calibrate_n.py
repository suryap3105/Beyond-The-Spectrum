"""Direct-only final-night replication and monotone PIT recalibration estimated on training records."""
from post_n import *
from base_h import parent_data
from scipy.special import ndtri
from timing_n import th
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp]
    grid=bank()[0];cases={};rows=[];fits=[];risk=[]
    # Recompute training forecasts with the priors of the specific outer training partition.
    # Cache per-class predictions for reuse across priors.
    for i,o in enumerate(p.index):
        a,_=curves[o];sel=th.choose(a,cost[o],MAIN,0)[0]
        d=th.observed(a,sel,0,True);u=np.floor(d[:,0])<np.floor(d[-1,0])
        if u.sum()<2:continue
        a,b=d[u],d[~u];e=p.at[o,'MWEBV']
        v=likelihood(grid,a,e);w,l,n=conditional(v)
        mu=forward(grid,b[:,0]-a[0,0],b[:,1],e)
        ok=np.isfinite(mu);pm=ok*w.ravel()[None,:];mu=np.nan_to_num(mu)
        sd=np.hypot(b[:,3,None],.16*mu);Y=b[:,2]
        def mix(x):return (pm*x).reshape(len(b),3,-1).sum(2)
        cdf=mix(stdtr(4,(Y[:,None]-mu)/sd));pdf=mix(np.exp(logt(Y[:,None],mu,sd)));mass=mix(1.)
        A=np.array([a[a[:,1]==j][-1] if np.any(a[:,1]==j) else a[-1] for j in b[:,1]])
        gm,C=gp(a,b);gs=np.sqrt(C.diagonal()+b[:,3]**2);ps=np.sqrt(A[:,3]**2+b[:,3]**2+(.30*A[:,2])**2)
        cases[o]=l,mass,pdf,cdf,(gaussian(Y,gm,gs),ndtr((Y-gm)/gs)),(gaussian(Y,A[:,2],ps),ndtr((Y-A[:,2])/ps))
        if not i%500:print(i,flush=True)
    for k in range(5):
        tr,_,_,te=roles(h,k);tr=tr[sp[tr]];te=te[sp[te]]
        prior=np.bincount(y[tr])/len(tr)
        records=[]
        for i in np.r_[tr,te]:
            o=h.index[i]
            if o not in cases:continue
            l,mass,pdf,cdf,gp0,last=cases[o];pi=softmax(np.log(prior)+l);den=mass@pi
            assert min(den)>0
            sed=(-np.log((pdf@pi/den).clip(1.e-300)),cdf@pi/den)
            for model,(loss,pit) in [('sed',sed),('gp',gp0),('last',last)]:
                z=ndtri(np.clip(pit,1.e-12,1-1.e-12))
                for a,b in zip(loss,z):
                    records.append(dict(oid=o,model=model,training=i in tr,train_class=y[i] if i in tr else -1,loss=a,z=b,weight=1./len(z)))
        r=pd.DataFrame(records)
        for model,s in r.groupby('model'):
            fit=s[s.training];test=s[~s.training];v=np.sqrt(np.average(fit.z**2,weights=fit.weight)).clip(.4,2.)
            assert set(fit.train_class)=={0,1,2} and set(test.train_class)=={-1}
            # One deployable scale across labels. Compare equal-class NLL to a conservative coverage floor.
            variances=[];floor=v
            for _,grp in fit.groupby('train_class'):
                variances.append(np.average(grp.z**2,weights=grp.weight))
                idx=np.argsort(abs(grp.z.to_numpy()));u=abs(grp.z.to_numpy())[idx]
                c=np.cumsum(grp.weight.to_numpy()[idx]);c/=c[-1]
                for level in [.68,.95]:
                    floor=max(floor,u[np.searchsorted(c,level)]/ndtri((1+level)/2))
            equal=np.sqrt(np.mean(variances)).clip(.4,2.)
            fits.append(dict(fold=k,model=model,n=fit.oid.nunique(),scale=v,equal=equal,guard=floor))
            for mode,scale in [('native',1.),('calibrated',v),('equal',equal),('guard',floor)]:
                # F* = Phi(Phi^-1(F)/scale). Apply Jacobian to the original density.
                c=ndtr(test.z/scale);loss=test.loss+np.log(scale)+.5*test.z**2*(scale**-2-1)
                z0=test.assign(nll=loss,in68=abs(c-.5)<=.34,in95=abs(c-.5)<=.475)
                a=z0.groupby('oid')[['nll','in68','in95']].mean().reset_index()
                rows+=a.assign(fold=k,model=model,mode=mode).to_dict('records')
    a=table(rows,'calibrated_events');table(fits,'scales')
    rng=np.random.default_rng(1801)
    for name,use in [('all',sp),('Ibc',sp&(y==2)),('ordinary',sp&h.subtype.isin(['SN Ib','SN Ic']).to_numpy())]:
        q=a[a.oid.isin(h.index[use])]
        for (model,mode),b in q.groupby(['model','mode']):
            u=b.set_index('oid');old=q[(q.model=='gp')&(q['mode']==mode)].set_index('oid').loc[u.index]
            d=(u.nll-old.nll).to_numpy();lo,hi=np.quantile(d[rng.integers(len(d),size=(2000,len(d)))].mean(1),[.025,.975])
            risk.append(dict(group=name,model=model,mode=mode,n=len(b),nll=b.nll.mean(),in68=b.in68.mean(),in95=b.in95.mean(),delta=d.mean(),lo=lo,hi=hi))
    print(table(risk,'calibrated').round(4).to_string(index=False))
if __name__=='__main__':run()
