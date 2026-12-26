"""Exploratory dual certificate after the size-dependent risk counterexample. No power selection."""
from stats5 import *

def dual(blocks,ell,mu,p=CEIL):
    # For every mu > 0 this upper bounds log MGF whenever the weighted mean is >= p.
    n=sum(b*m for b,m in blocks)
    result=-mu*n*p
    for b,m in blocks:
        a=-np.expm1(-ell*b)
        q=np.clip(1/a-1/(mu*b),0,1)
        result=result+m*(np.log(1-q+q*np.exp(-ell*b))+mu*b*q)
    return result

def certificate(blocks):
    n=sum(b*m for b,m in blocks)
    assert n>=1500
    ell=np.geomspace(1e-4,12,1024)
    # Search only for tighter bounds. Validity does not require convergence to the maximizer.
    lo=np.full_like(ell,1.e-10)
    hi=np.full_like(ell,100.)
    for _ in range(50):
        mu=(lo+hi)*.5
        mean=sum(m*b*np.clip(1/(-np.expm1(-ell*b))-1/(mu*b),0,1) for b,m in blocks)/n
        lo=np.where(mean<CEIL,mu,lo)
        hi=np.where(mean<CEIL,hi,mu)
    mgf=dual(blocks,ell,hi)+1.e-8
    allowed=(np.log(A)-mgf)/ell
    j=np.argmax(allowed)
    k=max(0,min((n+1)//100,math.floor(allowed[j])+1))
    return dict(rank=k,ell=ell[j],mu=hi[j],tail_bound=np.exp(mgf[j]+ell[j]*(max(1,k)-1)))
def run(out):
    check();out.mkdir();data=[]
    for n in (1500,2000,3000,4500,6000,9000,12000):
        for s in ("singleton","historical_sizes","unequal","ten"):
            blocks=hist(layout(n,s)[0])
            rec=certificate(blocks)
            k=rec["rank"]
            b,m=max(blocks)
            risk=n*CEIL/(b*m)
            tail=binom.cdf((k-1)//b,m,risk) if k and risk<=1 else None
            common=exact_failure(blocks,k,CEIL)
            if k:
                assert common<=rec["tail_bound"]<=A
                assert tail is None or tail<=rec["tail_bound"]
            data.append(dict(n=n,scenario=s,**rec,common_tail=common,largest_only_tail=tail,
                             status="exploratory" if k else "withheld"))
    write(out,"certificates.csv",data)
if __name__=="__main__":run(D/"robust")
