"""Count-design simulations only. No individual from an evaluation window is sampled."""
from base import *
from scipy.special import logit
from concurrent.futures import ProcessPoolExecutor

def library(z):
    # Two de-identified sets of paired scores. No dates or identities in the simulator.
    columns=C["arms"]
    return z.loc[z.y.eq(1),columns].to_numpy(float),z.loc[z.y.eq(0),columns].to_numpy(float)

def geometry(pos,neg):
    require(np.isfinite(np.r_[pos,neg]).all() and np.all((np.r_[pos,neg]>0)&(np.r_[pos,neg]<1)),"Logit support")
    p=len(pos); m=len(neg)
    # At each positive threshold, how many positives and controls rank at least as high?
    order_p=np.argsort(-pos,kind="stable")
    order_n=np.argsort(-neg,kind="stable")
    tp=np.searchsorted(-pos[order_p],-pos,side="right")
    fp=np.searchsorted(-neg[order_n],-pos,side="right")
    return order_p,order_n,tp,fp

def grid(pos,neg):
    a=geometry(pos[:,0],neg[:,0]); b=geometry(pos[:,1],neg[:,1])
    # k is the number of distinct logit gaps strictly crossed. All equal gaps move together.
    dif=logit(neg[:,0,None])-logit(pos[None,:,0])
    gaps=np.unique(dif)
    ranks=np.searchsorted(gaps,dif)+1
    jumps=np.zeros((len(gaps)+1,len(pos)),dtype=np.int32)
    for j in range(len(pos)):jumps[:,j]=np.bincount(ranks[:,j],minlength=len(gaps)+1)
    fp=len(neg)-np.cumsum(jumps,axis=0,dtype=np.int32)
    zero=int(np.searchsorted(gaps,0.,side="left"))
    require(np.array_equal(fp[zero],a[3]),"Original ties must be preserved")
    return a,b,fp,zero

def population(z,n,p,info):
    pos,neg=z
    a,b,fp,_=info
    ratio=((n-p)/len(neg))/(p/len(pos))
    baseline=np.mean(b[2]/(b[2]+b[3]*ratio))
    effects=(a[2]/(a[2]+fp*ratio)).mean(axis=1)-baseline
    require(np.all(np.diff(effects)>=-1.e-14),"Nonmonotone population gain")
    return baseline,effects

def draws(m,p,n,rng,inner=NBOOT):
    # Map paired bootstrap draws of simulated parents back to original score cells.
    sample=np.r_[rng.integers(len(m[0]),size=p,dtype=np.int32),
                 len(m[0])+rng.integers(len(m[1]),size=n-p,dtype=np.int32)]
    k=len(m[0])+len(m[1])
    ids=sample[rng.integers(n,size=(inner,n),dtype=np.int32)]
    ids+=np.arange(inner,dtype=np.int32)[:,None]*k
    w=np.bincount(ids.ravel(),minlength=k*inner).reshape(inner,k).T.astype(np.int32)
    return w[:len(m[0])],w[len(m[0]):]

def prep(wp,wn,geom):
    op,on,tp,_=geom
    pos=np.vstack((np.zeros((1,wp.shape[1]),dtype=np.int32),np.cumsum(wp[op],axis=0,dtype=np.int32)))
    neg=np.vstack((np.zeros((1,wn.shape[1]),dtype=np.int32),np.cumsum(wn[on],axis=0,dtype=np.int32)))
    tpcount=pos[tp]
    return (wp*tpcount).astype(float),tpcount,neg,pos[-1]

def at(a,fp):
    numer,tp,neg,p=a
    denominator=tp+neg[fp]
    # Empty blocks have zero numerator. A unit divisor implements the zero summand.
    return (numer/np.maximum(denominator,1)).sum(axis=0)/p

def limit(v):
    return np.quantile(v,.025) if len(v)>=P["min_valid"] else np.nan

def single(z,info,n,p,rng,inner=NBOOT):
    a,b,fp,zero=info
    wp,wn=draws(z,p,n,rng,inner)
    valid=(wp.sum(0)>0)&(wn.sum(0)>0)
    nv=int(valid.sum())
    if nv<P["min_valid"]:return len(fp),np.nan,nv
    if nv!=inner:wp,wn=wp[:,valid],wn[:,valid]
    baseline=at(prep(wp,wn,b),b[3])
    prepared=prep(wp,wn,a)
    def lower(j):return limit(at(prepared,fp[j])-baseline)
    raw=lower(zero)
    left,right=(-1,zero) if raw>0 else (zero,len(fp))
    while left+1<right:
        middle=(left+right)//2
        if lower(middle)>0:right=middle
        else:left=middle
    return right,raw,nv

def batch(args):
    z,n,p,index,start,end=args
    info=grid(*z)
    rows=[]
    for j in range(start,end):
        rng=np.random.default_rng([SEED,1,index,j])
        level,raw,valid=single(z,info,n,p,rng)
        rows.append((j,level,raw,valid))
    return rows

def crossing(name,method,n,p,effects,counts,extras=None):
    sims=P["simulations"]
    # Wilson inversion at p=.8. The two crossings give a 95% MC interval on the MDE.
    frac=counts/sims
    from scipy.stats import norm
    z=norm.ppf(.975)
    mid=(frac+z*z/(2*sims))/(1+z*z/sims)
    radius=z*np.sqrt(frac*(1-frac)/sims+z*z/(4*sims*sims))/(1+z*z/sims)
    def first(values):
        a=np.flatnonzero((effects>=0)&(values>=P["required"]))
        return int(a[0]) if len(a) else None
    i,l,h=first(frac),first(mid+radius),first(mid-radius)
    def val(j):return float(effects[j]) if j is not None else np.nan
    result=dict(design=name,method=method,N=n,Ibc=p,simulations=sims,inner=NBOOT,mde=val(i),low=val(l),high=val(h),
           MDE_MC95=ci(val(i),val(l),val(h)),power=rate(counts[i],sims) if i is not None else "unattainable",
           previous_gain=val(i-1) if i else np.nan,previous_power=rate(counts[i-1],sims) if i else "n/a")
    examples=[]
    labels={"nearest_null":0.,"matched_gain":.0149,"old_full_gain":.0575,**(extras or {})}
    for label,e in labels.items():
        j=int(np.argmin(abs(effects-e)))
        examples.append(dict(design=name,method=method,N=n,Ibc=p,reference=label,target=e,actual=effects[j],
           successes=counts[j],simulations=sims,power=rate(counts[j],sims)))
    return result,examples

def shifted(name,method,n,p,thresholds):
    effects=np.arange(0,10001)/10000.
    num=np.searchsorted(np.sort(thresholds),effects,side="left")
    return crossing(name,method,n,p,effects,num)

def execute(out):
    z=library(development()[2])
    info=grid(*z)
    records=[]; examples=[]; trials=[]; curves=[]
    with ProcessPoolExecutor(max_workers=P["workers"]) as pool:
        for ix,(n,p) in enumerate(sample_sizes()):
            name=P["populations"][ix]
            base,effects=population(z,n,p,info)
            jobs=[(z,n,p,ix,k,min(k+25,P["simulations"])) for k in range(0,P["simulations"],25)]
            result=[]
            for j,block in enumerate(pool.map(batch,jobs),1):
                result+=block
                if j%10==0:print(name,len(result),"outer cohorts",flush=True)
            k=np.array([item[1] for item in result])
            lower=np.array([item[2] for item in result])
            v=int(info[-1])
            counts=np.cumsum(np.bincount(k,minlength=len(effects)+1))[:len(effects)]
            require(counts[v]==sum(lower>0),"Crossing count")
            for r in result:
                trials.append(dict(design=name,N=n,Ibc=p,outer=r[0],first_index=r[1],first_gain=effects[r[1]] if r[1]<len(effects) else None,
                    original_lower=r[2],valid=r[3]))
            ans,refs=crossing(name,"score_displacement",n,p,effects,counts,{"unshifted":effects[v]})
            ans.update(baseline_AP_library=base,unshifted_gain=effects[v],valid_min=min(x[3] for x in result))
            records.append(ans);examples+=refs
            threshold=np.where(np.isfinite(lower),effects[v]-lower,np.inf)
            ans2,refs2=shifted(name,"fixed_shape",n,p,threshold)
            records.append(ans2);examples+=refs2
            for j in np.unique(np.r_[np.flatnonzero(np.diff(counts,prepend=-1)),v,len(effects)-1]):
                curves.append(dict(design=name,N=n,Ibc=p,index=j,gain=effects[j],detected=counts[j],
                    power=rate(counts[j],P["simulations"])))
            print(ans,ans2,flush=True)
    save(out,"power",records);save(out,"references",examples);save(out,"outer",trials);save(out,"power_steps",curves)

if __name__=="__main__":
    with run("power") as out:execute(out)
