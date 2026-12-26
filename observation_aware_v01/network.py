"""Small NumPy temporal attention model and uncertain physical-shape representation."""
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import least_squares

# Rows are observer day, band (0=g/1=r), signed flux, standard error, detection, survey code.
def validate(v):
    if not (v.ndim==2 and v.shape[1]==6 and len(v)>0 and np.isfinite(v).all() and
            np.all(np.diff(v[:,0])>=0) and (v[:,3]>0).all() and np.isin(v[:,[1,4]],[0,1]).all() and
            (v[:,5]==v[0,5]).all()):
        raise ValueError("Invalid observations")


def sequence(v):
    validate(v)
    t,b,y,se,hit,survey=v.T
    t=t-t[0]
    scale=max(np.max(abs(y)),np.median(se))
    x=np.stack([np.ones(len(t)),b-.5,np.arcsinh(2*y/scale),np.log1p(se/scale),
                hit-.5,np.arcsinh(y/se)/4,np.log1p(np.diff(t,prepend=0))/3,survey],axis=1)
    phase=2*np.pi*t[:,None]*np.arange(1,7)/120
    return x,np.c_[np.cos(phase),np.sin(phase)]


def pack(views):
    n,m=len(views),max(map(len,views))
    x,f,mask=np.zeros((n,m,8)),np.zeros((n,m,12)),np.zeros((n,m),bool)
    for i,v in enumerate(views):
        x[i,:len(v)],f[i,:len(v)]=sequence(v)
        mask[i,:len(v)]=True
    return x,f,mask


class Temporal:
    """Time-feature modulation and two independent learned-query attention pools."""
    def __init__(self,seed=181):
        rng=np.random.default_rng(seed)
        self.params=[rng.normal(0,.13,size=s) for s in [(8,10),(12,10),(12,10),(10,2),(20,1),(1,)]]

    def forward(self,inputs):
        x,f,mask=inputs
        w,g,b,q,u,c=self.params
        scale=1+f@g
        z=np.tanh((x@w)*scale+f@b)
        att=softmax(np.where(mask[:,:,None],z@q,-np.inf),axis=1)
        pool=(att.transpose(0,2,1)@z).reshape(len(z),-1)
        self.cache=(x,f,z,scale,att,pool)
        return pool,(pool@u+c).ravel()

    def gradients(self,dl):
        x,f,z,scale,att,pool=self.cache
        w,g,b,q,u,c=self.params
        dpool=(dl[:,None]*u.T).reshape(len(x),2,-1)
        da=z@dpool.transpose(0,2,1)
        dlogit=att*(da-(att*da).sum(1,keepdims=True))
        dz=(att@dpool+dlogit@q.T)*(1-z**2)
        def product(a,b):
            return a.reshape(-1,a.shape[-1]).T @ b.reshape(-1,b.shape[-1])
        return [product(x,dz*scale),product(f,dz*(x@w)),product(f,dz),product(z,dlogit),
                pool.T@dl[:,None],np.array([dl.sum()])]

    def fit(self,views,y,weight,epochs=18):
        inputs=pack(views)
        y=np.asarray(y,float)
        weight=weight/np.sum(weight)
        m,v=[np.zeros_like(a) for a in self.params],[np.zeros_like(a) for a in self.params]
        for i in range(1,epochs+1):
            _,s=self.forward(inputs)
            for j,d in enumerate(self.gradients((expit(s)-y)*weight)):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                self.params[j]-=.025*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
        return self

    def transform(self,views):
        return self.forward(pack(views))[0]


def flux(p,t,b):
    # Shared multiband extension of a logistic rise with a continuous
    # linear plateau and exponential tail. b=0 for g.
    a,t0,rise,plateau,drop,fall,colour,lag,drift,jitter=p
    dt=t-t0-(1-b)*lag
    start=expit(dt/np.exp(rise))
    duration=np.exp(plateau)
    slope=.85*expit(drop)
    late=np.maximum(0,dt-duration)
    level=(1-slope*np.minimum(dt/duration,1))*np.exp(-late/np.exp(fall))
    return np.exp(a+(1-b)*(colour+drift*np.tanh(dt/30)))*start*level


def posterior(v,seed):
    validate(v)
    t,b,y,se,hit,_=v.T
    t=t-t[0]
    norm=max(abs(y).max(),np.median(se))
    y,se=y/norm,se/norm
    centre=np.array([.1, t[np.argmax(y)]-10, np.log(7),np.log(22),-1.,np.log(34),0.,0.,-.2,-3.5])
    sd=np.array([.8,18.,.8,.85,1.5,.85,.6,5.,.55,.8])
    def residual(z):
        p=centre+sd*z
        variance=se**2+np.exp(2*p[-1])
        # Include the Gaussian normalization when estimating intrinsic scatter.
        return np.r_[(y-flux(p,t,b))/np.sqrt(variance),np.sqrt(np.log1p(np.exp(2*p[-1])/se**2)),z]
    fit=least_squares(residual,np.zeros(10),bounds=(-4,4),max_nfev=100)
    cov=np.linalg.pinv(fit.jac.T@fit.jac,hermitian=True)
    draws=np.random.default_rng(seed).multivariate_normal(fit.x,cov,size=64)
    p=centre+sd*np.clip(draws,-4,4)
    p[:,[0,2,3,5,9]]=np.exp(p[:,[0,2,3,5,9]])
    p[:,4]=.85*expit(p[:,4])
    return p, bool(fit.success and np.all(np.abs(fit.x)<3.99))


def support(v):
    validate(v)
    d=v[v[:,4]==1]
    if len(d)==0:
        return np.zeros(9)
    t,b,y,s=d[:,:4].T
    peak=t[np.argmax(y)]
    nights=np.unique(np.floor(t))
    g,r=t[b==0],t[b==1]
    pairs=int((abs(g[:,None]-r)<1.5).any(axis=1).sum())
    return np.array([len(nights),np.ptp(t),np.median(np.diff(nights)) if len(nights)>1 else 0.,
                     peak-t[0],t[-1]-peak,pairs,np.max(y/s),27.5-2.5*np.log10(max(1.e-9,max(y))),v[0,5]])
