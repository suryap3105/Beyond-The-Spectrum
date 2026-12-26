"""Paper-era ZTF dynesty likelihood. Algebraically vectorized, inverse CDF via ndtri."""
import numpy as np, yaml, time, json
from pathlib import Path
from scipy.special import ndtri,ndtr
from dynesty import NestedSampler
C=Path('confirmation')
def fit(job):
    i,x=job
    t,b,f,e=x.T
    red=b==1
    if not red.any():red=np.ones(len(t),bool)
    peak=np.argmax(np.where(red,f-e,-np.inf))
    F=f[peak]-e[peak]
    pri=yaml.safe_load(Path('.temp/compat/superphot_plus/surveys/ztf.yaml').read_text())['priors']['bands']
    lo,hi,mu,sd=np.array([list(p.values()) for band in ('r','g') for p in pri[band].values()]).T
    lo[3]+=t[peak];hi[3]+=t[peak];mu[3]+=t[peak]
    a=ndtr((lo-mu)/sd);w=ndtr((hi-mu)/sd)-a
    def prior(u):return mu+sd*ndtri(a+w*u)
    j=1-b.astype(int)
    e2=e**2
    def ll(q):
        if q[6]+q[13]>-.8:return -np.inf
        A,B,G,T,R,D,S,Ag,Bg,Gg,Tg,Rg,Dg,Sg=q
        G,R,D=10**G,10**R,10**D
        Bg,Gg,Rg,Dg=B*10**Bg,G*10**Gg,R*10**Rg,D*10**Dg
        if B*(G+D)>1 or Bg*(Gg+Dg)>1:return -np.inf
        if np.exp(-G/R)*(1-B*(G+R))>B*R or np.exp(-Gg/Rg)*(1-Bg*(Gg+Rg))>Bg*Rg:return -np.inf
        amp,beta,gamma,t0,r,d,s2=np.array([[F*10**A,B,G,T,R,D,(F*10**S)**2],
                [F*10**(A+Ag),Bg,Gg,T+Tg,Rg,Dg,(F*10**(S+Sg))**2]])[j].T
        dt=t-t0
        y=amp/(1+np.exp(np.minimum(-dt/r,700)))*(1-beta*np.minimum(dt,gamma))*np.exp(np.minimum((gamma-dt)/d,0))
        v=s2+e2
        return -.5*np.sum(np.log(2*np.pi*v)+(f-y)**2/v)
    rng=np.random.default_rng([42,int(i)])
    t0=time.monotonic()
    s=NestedSampler(ll,prior,14,sample='rwalk',bound='single',nlive=50,rstate=rng)
    s.run_nested(maxiter=5000,dlogz=.4,print_progress=False)
    y=s.results.samples_equal(rstate=rng)
    return int(i),y,dict(n=len(t),draws=len(y),calls=int(s.ncall),seconds=time.monotonic()-t0)
def benchmark():
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    g=pd.read_parquet('a_input/lightcurves.parquet')
    g=g[g.idx<924]
    s=g.groupby('idx')
    sizes=s.size()[s.band.nunique()==2].sort_values()
    ids=sizes.index[np.linspace(.05,.95,12).__mul__(len(sizes)).astype(int)]
    jobs=[(i,s.get_group(i)[['t','band','flux','sigma']].to_numpy()) for i in ids]
    t=time.monotonic()
    with ProcessPoolExecutor(6) as pool:stats={str(i):r for i,_,r in pool.map(fit,jobs)}
    elapsed=time.monotonic()-t
    print(elapsed,stats)
    with (C/'timing.json').open('x') as f:json.dump(dict(seconds=elapsed,workers=6,rows=stats),f,indent=2)
if __name__=='__main__':benchmark()
