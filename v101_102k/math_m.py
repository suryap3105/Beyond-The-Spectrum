"""All inputs to a simulation belong to one training subject. No spectrum, host or target label is a feature."""
from base_m import *
from scipy.optimize import minimize,minimize_scalar
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
def check():
    lock();assert sha(D/'amendment.json')==(D/'amendment.sha256').read_text().strip()
def kernel(a,b,s,length=12.,rho=.65):
    x=np.sqrt(3)*abs(a[:,0,None]-b[None,:,0])/length
    return s*s*(1+x)*np.exp(-x)*np.where(a[:,1,None]==b[None,:,1],1.,rho)
def posterior(a,b,length=12.,rho=.65):
    # Constant mean learned from this subject alone. Noise is propagated once through a latent posterior.
    f=a[:,2];s=max(np.max(abs(f)),1.)
    mu=.5*np.median(f)
    K0=kernel(a,a,s,length,rho)+np.diag(a[:,3]**2+1e-9*s*s)
    C=kernel(b,a,s,length,rho)
    A=np.linalg.solve(K0,C.T).T
    M0=mu+A@(f-mu);cov=kernel(b,b,s,length,rho)-A@C.T
    cov=.5*(cov+cov.T)+np.eye(len(b))*1e-8*s*s
    return M0,cov
def draw(a,pars,rng,mode):
    b=a.copy();mu,L=pars
    if mode!='jitter':b[:,2]=mu+L@rng.normal(size=len(b))
    scale=.55 if mode=='jitter' else 1.
    b[:,2]+=rng.normal(size=len(b))*scale*a[:,3]
    if mode=='jitter':b[:,3]*=np.hypot(1.,scale)
    # Shared band offsets, with the same multiplicative flux-unit change on errors.
    b[:,2:]*=10**(-.4*rng.normal(0,.012,2)[b[:,1].astype(int),None])
    b[0]=a[0];keep=np.ones(len(b),bool)
    # Approximate detection truncation for previously high-SNR followup. Never invent a time or a filter.
    if mode in ['weather','stress']:
        keep=(a[:,2]<5*a[:,3])|(b[:,2]>=5*b[:,3])
        if len(b)>1 and rng.random()<.22:
            night=np.floor(rng.choice(b[1:,0]));keep&=np.floor(b[:,0])!=night
        keep[0]=True
    return b[keep]
def represent(a,e):
    # Derived only from the current history, with explicit missing-value indicators in the design.
    t=a[:,0]-a[0,0];f=a[:,2];sig=a[:,3];band=a[:,1].astype(int);sn=f/sig
    good=sn>=3;mag=27.5-2.5*np.log10(f.clip(1.e-8))-np.where(band==0,3.30,2.29)*e
    v=[len(a),sum(band==0),sum(good),len(np.unique(np.floor(a[:,0]))),t[-1],np.median(sn),mag[0],np.min(mag[good]) if good.any() else np.nan]
    for j in range(2):
        ok=np.flatnonzero((band==j)&good)
        if not len(ok):v.extend([np.nan]*6);continue
        i,k=ok[0],ok[-1];m=ok[np.argmin(mag[ok])];dt=t[k]-t[i]
        slope=(mag[k]-mag[i])/dt if dt>=2 else np.nan
        se=1.086*np.hypot(1/sn[k],1/sn[i])/dt if dt>=2 else np.nan
        v.extend([mag[i],mag[m],t[m],mag[k]-mag[m],slope,se])
    c=V.pairs(a,e);c=c[c[:,2]<=.25];v.append(len(c));v.extend(c[0,1:3] if len(c) else [np.nan]*2)
    if len(c)>=2 and c[-1,0]-c[0,0]>=3:
        dt=c[-1,0]-c[0,0];v.extend([(c[-1,1]-c[0,1])/dt,np.hypot(c[-1,2],c[0,2])/dt])
    else:v.extend([np.nan]*2)
    return np.array(v,float)
def encode(x,u):
    q=np.nanpercentile(x[u],[25,50,75],axis=0);center=np.nan_to_num(q[1]);s=q[2]-q[0];s=np.where(s>1e-6,s,1.)
    def trans(z):
        return np.c_[np.nan_to_num(((z-center)/s).clip(-6,6)),.75*np.isnan(z)]
    return trans
def allocation(y,X):
    dist=cdist(X,X,'sqeuclidean');np.fill_diagonal(dist,np.inf)
    neigh=np.argsort(dist,axis=1,kind='stable')[:,:5];hard=(y[neigh]!=y[:,None]).mean(1)
    same=dist.copy();same[y[:,None]!=y[None,:]]=np.inf
    partner=np.argsort(same,axis=1,kind='stable')[:,:5]
    assert np.all(y[partner]==y[:,None]) and not (partner==np.arange(len(y))[:,None]).any()
    return hard,partner
def samples(y,hard,kind,rng):
    counts=np.bincount(y);sets=[]
    for c,n in enumerate(counts):
        ids=np.flatnonzero(y==c);N=max(counts)-n
        if kind=='half':N=N//2
        if not N:continue
        if kind in ['random','smote','gp','jitter']:
            sets.append(rng.choice(ids,N));continue
        w=hard[ids]
        if kind=='moderate':w=.25+w*(1.25-w)
        w=w if w.sum()>0 else np.ones_like(w)
        f=N*w/w.sum();r=np.floor(f).astype(int)
        r[np.lexsort((rng.random(n),-(f-r)))[:N-r.sum()]]+=1
        assert r.sum()==N
        sets.append(np.repeat(ids,r))
    return np.concatenate(sets)
def calibration(prob,t,ca,prior):
    # Undo changes in the sampling prior then fit a regularized logit temperature and offsets.
    log=np.log(prob.clip(1e-6))+np.log(prior)
    z=log[ca];y=t[ca]
    def fun(x):
        a=z*x[0]+np.r_[0,x[1:]]
        return (logsumexp(a,axis=1)-a[np.arange(len(y)),y]).sum()+2*np.sum((x-[1,0,0])**2)
    r=minimize(fun,[1.,0.,0.],method='L-BFGS-B',bounds=[(.15,3),(-2,2),(-2,2)])
    assert r.success,r.message
    return softmax(log*r.x[0]+np.r_[0,r.x[1:]],axis=1),r.x
def pool(old,new,t,ca):
    u=np.log(old.clip(1.e-10));v=np.log(new.clip(1.e-10))-u
    def score(b):
        x=u[ca]+b*v[ca]
        return (logsumexp(x,axis=1)-x[np.arange(sum(ca)),t[ca]]).sum()+5*b*b
    r=minimize_scalar(score,bounds=(0.,.65),method='bounded')
    b=r.x if score(0)>r.fun else 0.
    return (softmax(u+b*v,axis=1) if b else old),b
