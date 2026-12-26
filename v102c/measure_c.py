"""Matched-epoch color and conditional flux-profile correction. No phenotype input."""
from prepare_c import *
from fit_p import fit,curve
from numba import njit
grid=bank(); shape=summary_grid(grid)
def pairs(d,ebv):
    z=d[d[:,2]>=3*d[:,3]]
    days=np.floor(z[:,0])
    out=[]
    for date in np.unique(days):
        v=z[days==date]
        if len(v)<2 or np.ptp(v[:,1])==0:continue
        stats=[]
        for band in (0,1):
            t,b,f,e=v[v[:,1]==band].T
            w=e**-2
            flux=w@f/w.sum()
            stats.append([w@t/w.sum(),27.5-2.5*np.log10(flux)-[3.30,2.29][band]*ebv,(2.5/np.log(10))**2/(w.sum()*flux**2)])
        (tg,g,eg),(tr,r,er)=stats
        if abs(tg-tr)<=.5:out.append([.5*(tg+tr)-d[0,0],g-r,np.sqrt(eg+er),date,tg-tr])
    return np.array(out,float).reshape(-1,5)
def local(pairs,t,mu,sigma):
    # Local linear fit with a weak slope penalty and optional uncertain physical intercept.
    if len(pairs)==0:return mu,sigma,np.nan,np.nan,0.
    x=pairs[:,0]-t;use=abs(x)<=10
    if not use.any():return mu,sigma,np.nan,np.nan,0.
    v=pairs[use];x=x[use]
    w=np.exp(-.5*(x/5.)**2)/(v[:,2]**2+.045**2+(.06*v[:,4])**2)
    a=w.sum();b=w@x;c=w@(x*x)+1/.055**2
    h=a-b*b/c
    raw=((w@v[:,1])-b*(w@(x*v[:,1]))/c)/h
    scale=h**-.5
    if not np.isfinite(mu+sigma):return np.nan,np.nan,raw,scale,0.
    prior=1/(sigma**2+.10**2)
    return (mu*prior+raw*h)/(prior+h),(prior+h)**-.5,raw,scale,h/(prior+h)
def corrected(f,v):
    peak=f[2];m=f[8];u=f[21]
    values=[];aux=[]
    for dt,j in [(0,8),(15,9),(30,10)]:
        mu=m if dt==0 else m+f[j]
        sd=u if dt==0 else np.hypot(u,f[13+j])
        c,e,raw,se,w=local(v,peak+dt,mu,sd)
        values.append(c)
        aux.extend([e,w,raw-mu,se])
    # Leave unavailable quantities missing. No single-band color extrapolation.
    return np.r_[values[0],values[1]-values[0],values[2]-values[0],values[1],values[2]],np.r_[aux,len(v),np.ptp(v[:,0]) if len(v)>=2 else np.nan]
def profile(d,l,ebv):
    z=d.copy();z[:,0]-=d[0,0]
    a,b=summarize(z,l,ebv,grid,shape)
    return np.stack([a[0],b[0]])
def pack(d,l,e,f=None,gr=None):
    if f is None:f=profile(d,l,e)
    if gr is None:gr=B.summarize(d,e)
    v=pairs(d,e)
    m=measured(d,e)
    assert (len(v)>0)==np.isfinite(m[0])
    assert (len(v)>1 and np.ptp(v[:,0])>=5)==np.isfinite(m[4])
    obs=lambda w:np.r_[gr,w[:11],w[13:28]]
    a,b=corrected(f[1],v)
    return dict(gr=gr,observer=obs(f[1]),no_limits=obs(f[0]),measured=m,anchored=a,diagnostic=b,fit=f[1])
@njit(cache=True)
def model_at(z,g,t,ebv):
    p=0.;s=0.;m=0.
    best=z[:,0].max()
    for i in range(len(g)):
        a=curve(g[i],t,0);b=curve(g[i],t,1)
        if min(a,b)<.015 or min(z[i,1],z[i,2])<=0:continue
        value=-2.5*math.log10(a*z[i,1]/(b*z[i,2]))-1.01*ebv
        w=math.exp(.5*(z[i,0]-best))
        v=(2.5/math.log(10))**2*(z[i,3]/z[i,1]**2+z[i,4]/z[i,2]**2)
        p+=w;s+=w*value;m+=w*(value**2+min(v,9.))
    if p==0:return np.nan,np.nan
    return s/p,math.sqrt(max(0.,m/p-(s/p)**2))
import math
def hide(i,d,l,e):
    p=pairs(d,e)
    dates=p[p[:,3]!=np.floor(d[0,0])]
    if not len(dates):return None
    # One whole paired night, chosen before any fit and independent of its measured color.
    t,c,err,date,delta=dates[np.random.default_rng(102815+i).integers(len(dates))]
    k=d[np.floor(d[:,0])!=date]
    if not B.usable(k) or len(set(k[k[:,2]>=3*k[:,3],1]))<2:return None
    v=pairs(k,e);q=k.copy();q[:,0]-=d[0,0]
    z,_=fit(q,l,grid,0.,-1)
    m0,s0=model_at(z[0],grid,t,e);m,s=model_at(z[1],grid,t,e)
    h,u,raw,se,w=local(v,t,m,s)
    linear=np.interp(t,v[:,0],v[:,1]) if len(v) else np.nan
    return dict(i=i,night=date,offset=t,truth=c,err=err,delay=abs(delta),n_pairs=len(v),no_limits=m0,observer=m,
                corrected=h,raw=raw,linear=linear,sd=s,adapt_sd=u,weight=w,between=bool(len(v) and v[0,0]<t<v[-1,0]))
def build():
    verify()
    h,a,samples,ebv=data()
    x=dict(np.load(U/'main.npz'));ref=dict(np.load(U/'color_support.npz'))
    ids=h.index.append(a.index)
    assert np.array_equal(x['ids'][:N],h.index)
    blocks=[];masked=[]
    for i,((d,l),e) in enumerate(zip(samples,ebv)):
        f,g=(x['fit'][:,i],x['gr'][i]) if i<N else (None,None)
        blocks.append(pack(d,l,e,f,g))
        row=hide(i,d,l,e)
        if row:masked.append(row)
        if i%1000==0:print('Constructed',i,flush=True)
    z={k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
    assert np.allclose(z['measured'][:N],ref['measured'],equal_nan=True,atol=1.e-8)
    assert not np.isinf(z['observer']).any()
    np.savez_compressed(R/'features.npz',ids=ids.to_numpy(str),**z)
    dump(pd.DataFrame(masked),'hidden_colors')
    print(len(blocks),len(masked),'measured and masked',flush=True)
if __name__=='__main__':build()
