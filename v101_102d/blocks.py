"""Feature extraction for pre-ZTF host proxies and sparse history. All matrices share one object index."""
from cadence import *
from physical import distances
def mag_peak(d):
    out=np.full(4,np.nan)
    for b in (0,1):
        v=d[(d[:,1]==b)&(d[:,2]>=3*d[:,3])]
        if len(v):
            _,_,f,e=v[np.argmax(v[:,2])]
            out[b]=27.5-2.5*np.log10(f)
            out[2+b]=2.5/np.log(10)*e/f
    return out
def photometry(d,v):
    # Contrast signed flux to the discovery-channel peak in four fixed temporal bins, plus precision.
    out=np.full((2,12),np.nan)
    for b in (0,1):
        s=d[(d[:,1]==b)&(d[:,2]>=3*d[:,3])]
        c=v[v[:,1]==b]
        if not len(c):continue
        out[b,:2]=np.log1p(len(c)),np.max(c[:,2]/c[:,3])
        if not len(s):continue
        t,_,peak,_=s[np.argmax(s[:,2])]
        out[b,2:4]=np.min(c[:,0])-t,np.max(c[:,0])-t
        for j,a in enumerate([-200,-10,5,25]):
            u=c[(c[:,0]-t>=a)&(c[:,0]-t<[-10,5,25,200][j])]
            if not len(u):continue
            w=u[:,3]**-2
            mean=np.average(u[:,2],weights=w)
            err=w.sum()**(-.5)
            if u.shape[1]>4:
                # Offsets shared by all exposures drawn from the same reference image.
                for ref in np.unique(u[:,4]):
                    q=u[:,4]==ref
                    err=np.hypot(err,(w[q]@u[q,5])/w.sum())
            out[b,4+2*j:6+2*j]=mean/peak,err/peak
    return out.ravel()
def limits(d,v):
    a=np.full((2,8),np.nan)
    for b in (0,1):
        s=d[(d[:,1]==b)&(d[:,2]>=3*d[:,3])]
        u=v[v[:,1]==b]
        if not len(u):continue
        a[b,0]=np.log1p(len(u))
        if not len(s):continue
        t,_,peak,_=s[np.argmax(s[:,2])]
        depth=u[:,2]-(27.5-2.5*np.log10(peak))
        a[b,1]=np.max(depth)
        for k,sel in enumerate([u[:,0]<s[0,0],u[:,0]>s[-1,0]]):
            if not sel.any():continue
            offset=u[sel,0]-t
            i=-1 if k==0 else 0
            a[b,2+3*k:5+3*k]=offset[i],depth[sel][i],np.max(depth[sel])
    return a.ravel()
def jitter(v,rng):
    a=v.copy()
    a[:,2]+=rng.normal(size=len(a))*a[:,3]
    if v.shape[1]>4:
        for ref in np.unique(a[:,4]):a[a[:,4]==ref,2]+=rng.normal()*a[a[:,4]==ref,5]
    return a
def extract(x,obs,perturb='main'):
    n=len(x)
    out={key:np.full((n,dim),np.nan,'f4') for key,dim in [('gr',68),('peak',4),('extra',24),('forced',24),('limit',16),('visits',3)]}
    ok=np.zeros(n,bool)
    rng=np.random.default_rng(102121)
    for i,(d,a,f,l,first,stop) in enumerate(obs):
        if not B.usable(d):continue
        if perturb=='joint':
            nights=np.unique(np.floor(np.concatenate([v[:,0] for v in (d,a,f,l)])))
            choice=nights[rng.uniform(size=len(nights))>=.30]
            d,a,f,l=(v[np.isin(np.floor(v[:,0]),choice)] for v in (d,a,f,l))
            d,a,f=(jitter(v,rng) for v in (d,a,f))
        if perturb=='day30':
            # Forced offsets may use the later peak. Withhold that channel entirely at the early cutoff.
            d,a,l=(v[v[:,0]<=first+30] for v in (d,a,l))
            f=f[:0]
        if not B.usable(d):continue
        ok[i]=True
        ebv=x.MWEBV.values[i]
        out['gr'][i]=B.summarize(d,ebv)
        p=mag_peak(d);p[:2]-=ebv*np.array([3.30,2.29])
        out['peak'][i]=p
        if len(a):out['extra'][i]=photometry(d,a)
        if len(f):out['forced'][i]=photometry(d,f)
        if len(l):out['limit'][i]=limits(d,l)
        out['visits'][i]=np.log1p([len(a),len(f),len(l)])
    out['ok']=ok
    return out
def produce():
    x=target()
    obs=joblib.load(R/'observations.joblib')
    assert len(obs)==len(x)
    for tag in ['main','day30','joint']:
        u=extract(x,obs,tag)
        if tag=='main':
            a=T.load('day90')
            m=T.read().clean.values
            assert np.array_equal(u['ok'][:sum(m)],a['ok'][m])
            assert np.allclose(u['gr'][:sum(m)],a['gr'][m],equal_nan=True,atol=1e-5)
        assert all(not np.isinf(v).any() for v in u.values())
        np.savez_compressed(R/(tag+'.npz'),ids=x.index.to_numpy(str),**u)
        print(tag,sum(u['ok']),flush=True)
    (R/'blocks.done').write_text(str(len(obs)))
def luminosity(z,err,p):
    dm,der,_=distances(z)
    # Include measurement uncertainty, the velocity floor and the asymmetric distance-modulus interval.
    dl=distances(np.maximum(z-err,.0001))[0]
    dh=distances(z+err)[0]
    return np.column_stack([z,err,p[:,:2]-dm[:,None],np.hypot(p[:,2:],(err*der)[:,None]),dm-dl,dh-dm]).astype('f4')
def inputs(which='main'):
    h=pd.read_csv(R/'hosts.csv',index_col=0,dtype={'galaxy':str,'second_galaxy':str},float_precision='round_trip')
    a=pd.read_csv(R/'acquisition.csv',index_col=0,float_precision='round_trip')
    with np.load(R/(which+'.npz')) as f:
        x={k:f[k] for k in f.files}
    assert np.array_equal(x['ids'],h.index) and h.index.equals(a.index)
    ok=h.accepted & (h.release_bound<a.trigger)
    trusted=ok & h.z.notna()
    for key,field in [('host',''),('photo','photo_'),('spec','spec_')]:
        z=h[field+'z'].where(ok).to_numpy(float)
        e=h[field+('e' if field else 'ze')].where(ok).to_numpy(float)
        assert np.array_equal(np.isfinite(z),np.isfinite(e))
        x[key]=luminosity(z,e,x['peak'])
    z,e=x['host'][:,:2].T.astype(float)
    m=np.flatnonzero(np.isfinite(z))
    x['presence']=np.column_stack([np.isfinite(z),np.isfinite(x['spec'][:,0]),np.isfinite(x['photo'][:,0])]).astype('f4')
    x['zonly']=x['host'][:,:2]
    x['absolute']=x['host'][:,2:4]
    x['source_counts']=np.column_stack([x['presence'],x['visits']])
    if which!='day30':
        # Shift within cohort, never between development and later parents.
        other=np.arange(len(z))
        rng=np.random.default_rng(102010)
        for cohort in ['development','retrospective']:
            mask=m[a.cohort.values[m]==cohort]
            j=rng.permutation(mask)
            other[j]=np.roll(j,1)
        x['wrong']=luminosity(z[other],e[other],x['peak'])
        x['minus']=luminosity(np.maximum(.0001,z-e),e,x['peak'])
        x['plus']=luminosity(z+e,e,x['peak'])
        rival=trusted & h.second_z.notna()
        x['rival']=luminosity(np.where(rival,h.second_z,z),np.where(rival,h.second_ze,e),x['peak'])
        x['strict']=x['host'].copy()
        x['strict'][(h.assoc_weight<.95).values]=np.nan
        if which=='joint':
            flip=rng.uniform(size=len(z))>h.assoc_weight.fillna(0).values
            zz=z+rng.normal(size=len(z))*e
            zz[flip]=h.second_z.values[flip]
            ee=e.copy();ee[flip]=h.second_ze.values[flip]
            zz[~np.isfinite(z)]=np.nan;ee[~np.isfinite(z)]=np.nan
            x['host']=luminosity(np.maximum(zz,.0001),ee,x['peak'])
    return x
if __name__=='__main__':produce()
