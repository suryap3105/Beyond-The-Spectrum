"""Approximate SPM draws for augmentation, never needed to score a new event."""
from data import *
from scipy.special import expit

def spm(t,p):
    amp,t0,g,b,r,d=np.moveaxis(p,-1,0)
    x=t-t0[...,None]
    u=x-g[...,None]
    w=expit(u)
    early=1-b[...,None]*x/g[...,None]
    late=(1-b[...,None])*np.exp(np.clip(-u/d[...,None],-40,40))
    return amp[...,None]*expit(x/r[...,None])*((1-w)*early+w*late)

def draw(v,rng):
    t,f,e=v[:,0],v[:,2],v[:,3]
    peak=f.max()
    if len(t)<4 or np.ptp(t)<2:return None
    peak_t=t[f.argmax()]
    # Eight independent random walks for diversity, with an explicit broad regularizer.
    mu=np.array([1.3,peak_t-8,23,.32,4,32])
    sig=np.array([.65,12,22,.28,4,33])
    low=np.array([.5,-40,3,.005,.4,3])
    high=np.array([4,88,100,.96,25,180])
    def lp(p):
        resid=(spm(t,p)-f/peak)/np.hypot(e/peak,.08)
        return -.5*((resid**2).sum(1)+(((p-mu)/sig)**2).sum(1))
    q=np.clip(mu+rng.normal(size=(8,6))*sig*.38,low,high)
    cost=lp(q)
    # Vectorize independent transitions across chains, retaining the final states.
    for noise,u in zip(rng.normal(size=(96,8,6)),np.log(rng.random((96,8)))):
        proposal=q+noise*np.array([.075,1.7,2.2,.036,.6,3.5])
        valid=((proposal>=low)&(proposal<=high)).all(1)
        z=lp(np.clip(proposal,low,high))
        hit=valid&(u<(z-cost))
        q[hit]=proposal[hit]
        cost[hit]=z[hit]
    return q,peak

def augment(v,rng):
    a=v.copy()
    a[:,0]-=a[0,0]
    rows=[]
    for band in (0,1):
        z=a[a[:,1]==band]
        if not len(z):continue
        sim=np.tile(z,(8,1,1))
        fit=draw(z,rng)
        # Jitter actual detection schedules within half the nearest gap, up to 1.5 d.
        t=z[:,0]
        gap=np.diff(t)
        width=np.minimum(1.5,.45*np.minimum(np.r_[0,gap],np.r_[gap,0]))
        tt=t[None,:]+rng.uniform(-1,1,(8,len(t)))*width
        sim[:,:,0]=tt
        if fit is None:flux=np.array([np.interp(x,t,z[:,2]) for x in tt])
        else:
            p,peak=fit
            flux=peak*spm(tt,p)
        sim[:,:,2]=np.maximum(2*z[:,3],flux+.45*z[:,3]*rng.standard_t(5,size=flux.shape))
        rows.append(sim)
    y=np.concatenate(rows,axis=1)
    return np.stack([z[np.argsort(z[:,0],kind='stable')] for z in y])

def run():
    m,c=data()
    rng=np.random.default_rng(SEED)
    out={}
    for i,k in enumerate(m.index[m.role.isin(['fit','inner','refit_only'])]):
        out[k]=augment(c[k],rng)
        assert np.isfinite(out[k]).all() and (out[k][:,:,2]>0).all()
        if i%250==0:print('SPM',i,flush=True)
    print('synthetic parents and draws',len(out),len(out)*8)
    joblib.dump(out,W/'spm.joblib')
if __name__=='__main__':run()

