"""Marginal spectral likelihood on actual data. Class priors are training-only."""
from base_n import *
from math_m import posterior as gp
from scipy.special import stdtr,gammaln
K0=gammaln(2.5)-gammaln(2.)-.5*np.log(4*np.pi)
def bank(seed=186):
    z=np.load(D/f'grid{seed}.npz')
    return z['flux'],z['labels'],z['families'],z['names']
def forward(grid,time,bands,dust,ids=None):
    # No extrapolation. An unsupported phase has zero posterior mass.
    x=np.atleast_1d(np.asarray(time,float));b=np.atleast_1d(np.asarray(bands,int))
    assert min(x)>=-1.e-6 and max(x)<=90.00001
    i=x.clip(0,90).astype(int);w=(x.clip(0,90)-i)[:,None]
    if ids is None:
        a=grid[i,b];c=grid[(i+1).clip(max=90),b]
    else:
        a=grid[i[:,None],b[:,None],ids];c=grid[(i+1).clip(max=90)[:,None],b[:,None],ids]
    return np.where(w==0,a,a+w*(c-a))*10**(-.4*np.array([3.30,2.29,1.70])[b,None]*dust)
def logt(f,mu,sd):
    return K0-np.log(sd)-2.5*np.log1p(.25*((f-mu)/sd)**2)
def likelihood(grid,d,e,scatter=.16):
    x=forward(grid,d[:,0]-d[0,0],d[:,1],e)
    s=np.sqrt(d[:,3,None]**2+(scatter*x)**2)
    v=logt(d[:,2,None],x,s).sum(0)
    v[~np.isfinite(v)]=-np.inf
    return v
def conditional(logw):
    z=logw.reshape(3,-1);n=np.isfinite(z).sum(1)
    assert (n>0).all()
    l=logsumexp(z,axis=1);w=np.exp(z-l[:,None])
    return w,l-np.log(n),1/np.sum(w**2,axis=1)
def compressed(w,n=64):
    # Equal-mass deterministic quantile representatives within each class.
    u=(np.arange(n)+.5)/n
    return np.array([np.searchsorted(np.cumsum(t),u).clip(max=len(t)-1)+c*len(t) for c,t in enumerate(w)])
def train_prior(h,y,sp):
    P=np.zeros((len(h),3))
    for k in range(5):
        tr,ca,th,te=roles(h,k);u=tr[sp[tr]]
        P[te]=np.bincount(y[u],minlength=3)/len(u)
    return P
def gaussian(f,m,s):
    return .5*((f-m)/s)**2+np.log(s)+.5*np.log(2*np.pi)
def evaluate(a,b,e,grid,pri):
    v=likelihood(grid,a,e);w,l,n=conditional(v);post=softmax(l+np.log(pri))
    mu=forward(grid,b[:,0]-a[0,0],b[:,1],e)
    pm=(post[:,None]*w).ravel()[None,:]*np.isfinite(mu)
    mass=pm.sum(1);pm/=np.maximum(mass[:,None],1e-20);mu=np.nan_to_num(mu)
    sd=np.sqrt(b[:,3,None]**2+(.16*mu)**2);Y=b[:,2]
    avg=np.sum(pm*mu,axis=1)
    nll=-logsumexp(logt(Y[:,None],mu,sd)+np.log(pm.clip(1.e-300)),axis=1)
    pct=np.sum(pm*stdtr(4,(Y[:,None]-mu)/sd),axis=1)
    A=np.array([a[a[:,1]==j][-1] if np.any(a[:,1]==j) else a[-1] for j in b[:,1]])
    gm,C=gp(a,b);gs=np.sqrt(C.diagonal()+b[:,3]**2);ps=np.sqrt(A[:,3]**2+b[:,3]**2+(.30*A[:,2])**2)
    results={}
    for name,pred,loss,cdf in [('sed',avg,nll,pct),('gp',gm,gaussian(Y,gm,gs),ndtr((Y-gm)/gs)),('last',A[:,2],gaussian(Y,A[:,2],ps),ndtr((Y-A[:,2])/ps))]:
        results[name]=dict(nll=np.mean(loss),mae=np.mean(abs(pred-Y))/max(1.,np.max(abs(a[:,2]))),inside68=np.mean(abs(cdf-.5)<=.34),inside95=np.mean(abs(cdf-.5)<=.475))
    return results,min(mass),post
def main():
    h,y,sp,ref,views=get_h();p=h[sp];pri=train_prior(h,y,sp);logs=[];assess=[]
    for seed in [186,812]:
        grid,labels,families,names=bank(seed);summ=[];R0=[];C0=[];logs0=[]
        for i,o in enumerate(h.index):
            a=views[i];e=h.at[o,'MWEBV']
            if seed==812 and not sp[i]:continue
            v=likelihood(grid,a,e);w,l,n=conditional(v)
            # Scores and draws here contain no label-dependent selection.
            if seed==186:logs0.append(v.astype('f'))
            if sp[i]:
                R0.append(compressed(w));C0.append(l)
                summ.append(dict(oid=o,seed=seed,**dict(zip(['Ia','II','Ibc'],n)),**dict(zip(['l_Ia','l_II','l_Ibc'],l))))
                before=np.floor(a[:,0])<np.floor(a[-1,0])
                if sum(before)>=2:
                    result,mass,post=evaluate(a[before],a[~before],e,grid,pri[i])
                    for name,val in result.items():
                        assess.append(dict(oid=o,seed=seed,model=name,fold=int(h.fold.iloc[i]),n=sum(~before),mass=mass,**val))
            if not i%800:print(seed,i,flush=True)
        logs+=summ
        if seed==186:np.savez_compressed(D/'training_likelihood.npz',ids=h.index.to_numpy(str),log=np.array(logs0))
        np.savez_compressed(D/f'inference{seed}.npz',ids=p.index.to_numpy(str),draws=np.array(R0),evidence=np.array(C0))
        print('posterior',seed,flush=True)
    a=table(assess,'predictions');table(logs,'support')
    rows=[];rng=np.random.default_rng(167)
    for seed in [186,812]:
        for label,sub in [('all',sp),('Ibc',sp&(y==2)),('ordinary',sp&h.subtype.isin(['SN Ib','SN Ic']).to_numpy())]:
            r=a[(a.seed==seed)&a.oid.isin(h.index[sub])]
            for name in ['sed','gp','last']:
                q=r[r.model==name].set_index('oid');old=r[r.model=='gp'].set_index('oid').loc[q.index]
                d=(q.nll-old.nll).to_numpy();lo,hi=np.quantile(d[rng.integers(len(d),size=(2000,len(d)))].mean(1),[.025,.975])
                rows.append(dict(seed=seed,group=label,model=name,n=len(q),mass_under90=sum(q.mass<.9),nll=q.nll.mean(),mae=q.mae.mean(),inside68=q.inside68.mean(),inside95=q.inside95.mean(),nll_delta=d.mean(),lo=lo,hi=hi))
    print(table(rows,'forecast').round(4).head(9).to_string(index=False))
if __name__=='__main__':main()
