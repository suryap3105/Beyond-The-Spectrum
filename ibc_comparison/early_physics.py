"""Censored pre-trigger likelihood and signed flux residuals independent of class labels."""
from early_sources import *
from precision_data import bank
from physics import evaluate,tables,MODELS,NAMES,salt_flux,njit
from scipy.special import log_ndtr,logsumexp
from threadpoolctl import threadpool_limits

@njit(cache=True)
def predicted(k,param,z,obs,tab,amp):
    result=np.empty((3,len(obs)))
    for j in range(3):
        shift=(j-1)*1.5
        x=param.copy()
        x[0]+=shift
        if k==0:
            for i in range(len(obs)):
                t=(obs[i,0]-x[0])/(1+z)
                result[j,i]=amp*salt_flux(tab[0],int(obs[i,1]),z,t,x[1],x[2])
        else:
            evaluate(k,x,z,obs,tab,result[j])
    return result

def penalties(row,lim,force,ext):
    # A missing observation is neutral. Compare each hypothesis to the zero-flux model.
    a=np.vstack((lim,force))
    if not len(a):return np.zeros((4,2))
    a[:,2:]*=(10**(.4*ext[a[:,1].astype(int),None])/ZP)
    sigma=a[:,3].copy()
    a[:,3]=1./sigma**2
    m=len(lim)
    out=[]
    for k,name in enumerate(MODELS):
        v=np.array([row[name+'_'+q] for q in NAMES[k]])
        if k:v[1:]=np.log(v[1:])
        pred=predicted(k,v,row[name+'_z'],a,tables(),row['salt_x0'])
        # Integrate over small uncertainty in the date of explosion. Limit means a five-sigma upper bound.
        scale=np.hypot(sigma,.15*pred)
        cens=-2*log_ndtr((a[:m,2]-pred[:,:m])/scale[:,:m])
        # Heavy-tailed residual cost reduces artifacts from noisy difference images.
        resid=(a[m:,2]-pred[:,m:])/scale[:,m:]
        cost=5*np.log1p(resid**2/4)+2*np.log(scale[:,m:]/sigma[m:])
        def avg(loss):
            if not loss.shape[1]:return 0.
            b=loss.clip(0,36).sum(axis=1)
            return -2*logsumexp(-b/2,b=np.array([.25,.5,.25]))/np.sqrt(loss.shape[1])
        out.append([avg(cens),avg(cost)])
    return np.array(out)

def timing(visit,edge,force):
    peak=visit[:,2].max()
    dt=visit[:,0]-visit[0,0]
    rise=dt[visit[:,2].argmax()]
    out={'peak_day':rise}
    for j in [0,1]:
        m=visit[:,1]==j
        if not m.any():continue
        t=dt[m]
        v=visit[m,2]
        out[f'peak{j}']=t[v.argmax()]
        out[f'first{j}']=v[0]/v.max()
        for stop in [3,7,14]:
            y=v[t<=stop]
            if len(y)>1:
                out[f'dip{j}_{stop}']=np.min(y)/y[0]
                out[f'rise{j}_{stop}']=(y[-1]-y[0])/v.max()
        e=edge[edge[:,1]==j]
        if len(e):
            for frac in [.25,.5,1.]:
                r=e[e[:,2]<v.max()*frac]
                if len(r):
                    last=-r[:,0].max()
                    out[f'limit_gap{j}_{frac}']=last
                    out[f'rise_max{j}_{frac}']=last+t[v.argmax()]
        q=force[force[:,1]==j]
        # Use actual flux and error, including negative values. No source or class flags.
        for left,right in [(-20,-5),(-5,0),(0,5),(5,12)]:
            r=q[(q[:,0]>=left)&(q[:,0]<right)]
            if len(r):
                wt=(r[:,3]**2+(.04*peak)**2)**-1
                level=wt@r[:,2]/wt.sum()
                out[f'signed{j}_{left}']=level/v.max()
                out[f'snr{j}_{left}']=level*np.sqrt(wt.sum())
    return out

def observe(data,force,lim,row,ext):
    f=force
    # Signed flux replaces the censored event at the same epoch, never count the exposure twice.
    safe=lim
    if len(f) and len(lim):
        duplicate=(np.abs(lim[:,None,0]-f[:,0])<=2/86400)&(lim[:,None,1]==f[:,1])
        safe=lim[~duplicate.any(axis=1)]
    out=timing(data,lim,force)
    val=penalties(row,safe,f,ext)
    nondet=val[:,0] if len(safe)==len(lim) else penalties(row,lim,f[:0],ext)[:,0]
    for name,m in [('bound',nondet),('signed',val[:,1]),('joint',val.sum(1))]:
        for j,key in enumerate(MODELS):
            out[f'{name}_{key}']=m[j]
        for j,u in enumerate(MODELS):
            for l,w in enumerate(MODELS[:j]):
                out[f'{name}_{w}_{u}']=m[l]-m[j]
    return out

def make(p,c,mode,lims,fs):
    x=pd.read_parquet(DEST/'refined_base.parquet').loc[p.index]
    q=x.filter(regex='^free_').rename(columns=lambda t:t[5:])
    if mode=='fixed':
        h=x.filter(regex='^known_').rename(columns=lambda t:t[6:])
        q.loc[h.salt_z.notna()]=h.loc[h.salt_z.notna()]
    rows=[]
    empty=np.empty((0,4))
    for k,r in zip(p.index,q.to_dict('records')):
        a=p.loc[k]
        rows.append(observe(c[k],fs.get(k,empty),lims.get(k,empty),r,np.array([a.ext0,a.ext1])))
    b=pd.DataFrame(rows,index=p.index)
    assert not np.isinf(b.values).any()
    b.to_parquet(ROOT/f'early_{mode}.parquet')
    print(mode,len(b),b.shape,flush=True)

def inputs():
    p=cohort()
    c=joblib.load(ROOT/'detections.joblib')
    f=pd.read_parquet(ROOT/'forced.parquet')
    u=pd.read_parquet(ROOT/'limits.parquet')
    u['error']=u.flux/5
    def arrays(t):
        return {k:g[['dt','band','flux','error']].to_numpy(float) for k,g in t.groupby('parent')}
    return p,c,arrays(u),arrays(f)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for mode in ['fixed','free']:
            p,c,u,f=inputs()
            make(p,c,mode,u,f)

