"""Step-down test inversion and conditional selection-optimism diagnostics for the two original contrasts."""
from robust import *

COLS=["ref","A","raw"]
def combined(q):
    # Same stratified replicate for both tests for the sequential planning approximation only.
    parts=[]
    for flag,num in [(False,9),(True,42)]:
        idx=np.flatnonzero(q.registry_screen.eq(flag))
        parts.append((idx,weights(len(idx),SEED+1+int(flag),REP)))
    def batches():
        for a,b in zip(parts[0][1],parts[1][1]):
            w=np.empty((len(a),len(q)),int)
            w[:,parts[0][0]]=a;w[:,parts[1][0]]=b
            yield w
    return matrix(q,COLS,ws=batches())

def tail(v,theta=0.):
    return min(1.,2*(1+min((v<=theta).sum(),(v>=theta).sum()))/(len(v)+1))
def limits(v,level):
    x=np.sort(v)
    k=int(np.floor(level*(len(x)+1)/2))-1
    require(k>=0,"Inversion resolution")
    return x[k],x[-1-k]
def holm(tag,q,z):
    dif=z[:,1:]-z[:,[0]]
    rows=[]
    valid=dif[1:][np.isfinite(dif[1:]).all(axis=1)]
    require(len(valid)>=D["min_valid"],"Support")
    p=[tail(v) for v in valid.T]
    ix=np.argsort(p,kind="stable")
    adjusted=np.empty(2)
    adjusted[ix]=np.minimum(1.,np.maximum.accumulate(np.array(p)[ix]*[2,1]))
    for j,name in enumerate(["A","B"]):
        alpha=D["holm_alpha"];level=alpha if p[1-j]<=alpha/2 else alpha/2
        lo,hi=limits(valid[:,j],level)
        l,h=limits(valid[:,j],alpha/2)
        val=dif[0,j]
        require((lo>0 or hi<0)==(adjusted[j]<=alpha),"Holm inversion")
        rows.append(dict(endpoint=tag,model=name,N=len(q),Ibc=int(q.y.sum()),value=val,valid=len(valid),raw_p=p[j],
            holm_p=adjusted[j],rank=int(np.where(ix==j)[0][0])+1,inversion_level=level,low=lo,high=hi,
            component=ci(val,lo,hi),joint=ci(val,l,h),exclude_zero=bool(lo>0 or hi<0)))
    return rows

def excess(q,tag,case,gain,mask):
    v=gain[mask]
    require(len(v)>1,"Selection sample")
    err=float(np.std(v,ddof=1)/np.sqrt(len(v)));avg=float(np.mean(v))
    return dict(endpoint=tag,scenario=case,N=len(q),Ibc=int(q.y.sum()),count=len(v),replicates=len(gain),
        selection=rate(len(v),len(gain)),mean_excess=avg,MC95=ci(avg,avg-1.96*err,avg+1.96*err),
        spread=ci(avg,*np.quantile(v,[.025,.975])))
def delta(z):
    v=z[:,1:]-z[:,[0]]
    return v[0],v[1:]-np.nanmean(v[1:],axis=0)
def execute(out):
    _,_,m=inputs()
    a=strat(m,COLS);b=matrix(m,COLS)
    hs=[];rows=[]
    for tag,z in [("primary",a),("pooled",b)]:
        hs+=holm(tag,m,z)
        point,noise=delta(z)
        valid=np.all(np.isfinite(noise),axis=1)
        sim=point+noise[valid]
        winner=np.argmax(sim,axis=1)
        selected=noise[valid][np.arange(len(winner)),winner]
        rows.append(excess(m,tag,"best of two",selected,np.ones(len(winner),bool)))
        rows.append(excess(m,tag,"best given B",selected,winner==1))
    # A-to-original and B-to-incumbent hurdles. A hypothetical B-to-A comparison is never scored as a new model.
    pair=combined(m)
    good=np.isfinite(a[1:]).all(axis=1)&np.isfinite(pair[1:]).all(axis=1)
    needA=np.ones(good.sum(),bool)
    needB0=needA.copy();needBA=needA.copy()
    draws=[]
    for orig,sim in [(a,a),(b,pair)]:
        point,noise=delta(sim)
        x=point+noise[good]
        draws.append(noise[good])
        for ok,one,two,values in [(needA,1,0,x[:,0]),(needB0,2,0,x[:,1]),(needBA,2,1,x[:,1]-x[:,0])]:
            d=orig[:,one]-orig[:,two]
            margin=d[0]-np.nanquantile(d[1:],.025)
            ok&=values>margin
    survives=np.where(needA,needBA,needB0)
    for tag,noise in zip(["primary","pooled"],draws):
        rows.append(excess(m,tag,"sequential given B",noise[:,1],survives))
    save(out,"holm",hs);save(out,"optimism",rows)
    save(out,"paired_replicates",pd.DataFrame(np.hstack([a,b,pair]),columns=[f"{tag}_{key}" for tag in
        ("primary","pooled","conditional_pool") for key in COLS]))
    print(pd.DataFrame(hs).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":
    with run("multiplicity") as out:execute(out)
