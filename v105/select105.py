"""Inner selection is deterministic and cannot use the outer metrics."""
from math105 import *
import time
I={s:i for i,s in enumerate(METRICS)}
def qualify(v):
    valid=np.isfinite(v[:,I["precision_083"]])&(v[:,I["coverage"]]==1)&(v[:,I["abstained_Ibc"]]==0)
    for k,(lim,direction) in GATES.items():valid&=(v[:,I[k]]-lim)*direction>=-1.e-12
    return valid
def utility(a):
    return a[:,I["AP"]]+.50*a[:,I["low"]]+.25*a[:,I["recall"]]-.10*a[:,I["balanced"]]
def complexity(i):
    fam,pop,route,arch,cal,origin,cut,ret=POL[i]
    return ((1+int(arch>0))*(1+route),int(ret!=0),cut,cal,pop,i)
def choice(inner):
    val=inner[:,0,:]
    qualified=qualify(val)
    score=utility(val)
    ok=np.isfinite(score)
    if qualified.any():ok&=qualified
    if not ok.any():raise ValueError("No computable utility")
    best=score[ok].max()
    top=np.flatnonzero(ok&(score>=best-.005))
    return int(min(top,key=complexity)),int(qualified.sum()),float(best)
def run_bank(file,h,y,force=False):
    mode,k=file.stem.split("_")
    dst=F/file.name
    if dst.exists() and not force:return
    with np.load(file,allow_pickle=False) as a:
        assert a["stamp"].item()==B.sha(R/"plan.json")
        bank=a["scores"];v=a["idx"];sizes=a["sizes"];train=a["training"];log=a["log"]
    c,t,s,n=sizes
    ids=np.split(v,np.cumsum(sizes)[:3])
    assert all(not np.intersect1d(a,b).size for a,b in combinations([train]+ids,2))
    assert np.all(y[np.r_[train,v]]>=0)
    optional={}
    if mode!="screen":
        inner,pars=evaluate_bank(bank,h,y,v,sizes,"select")
        win,nq,best=choice(inner)
        b=reference(POL[win][0])
        optional.update(inner=inner[:,0,:],chosen=win,qualified=nq,best=best,reference=b)
    met,w=evaluate_bank(bank,h,y,v,sizes,"test")
    if mode!="screen":
        assert np.allclose(w,pars)
        for label,i in [("test",win),("ctrl",b)]:
            pp,d=apply(bank[:,:,:,-n:],i,w[i],h.Q_D.values[v[-n:]])
            optional[label+"_p"]=pp;optional[label+"_d"]=d
    tmp=dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,metrics=met,pars=w,ids=v[-n:],bank_hash=B.sha(file),**optional)
    tmp.replace(dst)
def main():
    locked(R/"plan.json")
    h,x,y,tr,te,f,side=layout()
    names=[f"outer_{j:03}" for j in range(5)]+[f"screen_{j:03}" for j in range(131)]+[f"boot_{j:03}" for j in range(25)]
    remaining=set(names)
    limit=time.monotonic()+4500
    while remaining:
        ready=sorted(n for n in remaining if (CACHE/(n+".npz")).is_file())
        if not ready:
            if time.monotonic()>limit:raise TimeoutError("Incomplete training banks")
            time.sleep(5)
            continue
        for n in ready:
            run_bank(CACHE/(n+".npz"),h,y)
            remaining.remove(n)
            if len(remaining)%10==0:print("Scored",len(names)-len(remaining),"of",len(names),"banks",flush=True)
    print("Nested and factorial scoring complete",flush=True)
if __name__=="__main__":main()
