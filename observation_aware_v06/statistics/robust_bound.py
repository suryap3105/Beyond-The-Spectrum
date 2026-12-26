"""Find candidate dual parameters using floating point. Only the directed verifier accepts a rank."""
from collections import Counter
import math
import numpy as np
from interval_arithmetic import precompute,bound,LIMIT

def validate(sizes,n):
    if type(n)!=int or n<=0 or type(sizes)!=tuple or not sizes or any(type(b)!=int or b<=0 for b in sizes) or sum(sizes)!=n:
        raise ValueError("an immutable positive integer partition of n is required")

def witness(sizes,n):
    blocks=sorted(Counter(sizes).items())
    t=np.unique(np.r_[np.geomspace(.00001,16,96),np.linspace(.005,1.5,48),[.02,.2,1,4,10]])
    lo=np.full_like(t,1e-12);hi=np.full_like(t,100.)
    log=[]
    for i in range(46):
        mid=(lo+hi)/2
        value=sum(b*m*np.clip(1/(-np.expm1(-t*b))-1/(b*mid),0,1) for b,m in blocks)
        test=value*1410<32*n
        # All binary search steps exactly reconstructible from the recorded bit vectors.
        log.append(np.packbits(test).tobytes().hex())
        lo=np.where(test,mid,lo);hi=np.where(test,hi,mid)
    logproduct=-hi*n*32/1410
    for b,count in blocks:
        q=np.clip(1/(-np.expm1(-t*b))-1/(b*hi),0,1)
        with np.errstate(divide="ignore"):
            logproduct+=count*(np.logaddexp(np.log1p(-q),np.log(q)-t*b)+hi*b*q)
    max_count=(math.log(.005)-logproduct)/t
    j=int(np.argmax(max_count))
    return dict(x=format(math.exp(-float(t[j])),".17g"),mu=format(float(hi[j]),".17g"),
          grid=t.tolist(),initial_mu=[1e-12,100.],branch_bits=log,mu_upper=hi.tolist(),
          log_first=logproduct.tolist(),objective=max_count.tolist(),selected=j)

def solve(sizes,n,independent=False,unresolved=0):
    if type(n)!=int or type(unresolved)!=int or not 0<=unresolved<=n:raise ValueError("unknown count")
    validate(sizes,n-unresolved)
    out=dict(sizes=sizes,n=n,independent=independent is True,unknown=unresolved,rank=0)
    if independent is not True or unresolved or n<1500 or n>100000:
        return dict(out,status="withheld")
    trace=witness(sizes,n)
    x,mu=trace["x"],trace["mu"]
    base=precompute(sizes,x,mu)
    low,high=0,(n+1)//100
    probes=[]
    while low<high:
        k=(low+high+1)//2
        cert=bound(base,x,k)
        probes.append([k,str(cert)])
        if cert<=LIMIT:low=k
        else:high=k-1
    return dict(out,status="certified" if low else "no certificate",rank=low,
                upper=str(bound(base,x,max(1,low))),x=x,mu=mu,trace=trace,probes=probes)

def verify(record):
    b=tuple(record["sizes"]);n=record["n"];k=record["rank"]
    if type(record["unknown"])!=int or not 0<=record["unknown"]<=n:return False
    validate(b,n-record["unknown"])
    if type(k)!=int or not 0<=k<=(n+1)//100:return False
    if record["status"]=="withheld":return k==0 and (n<1500 or n>100000 or record["unknown"] or record["independent"] is not True)
    if record["unknown"] or record["independent"] is not True or not 1500<=n<=100000:return False
    base=precompute(b,record["x"],record["mu"])
    u=bound(base,record["x"],max(1,k))
    return (str(u)==record["upper"] and (k==0 or u<=LIMIT) and
       (k==(n+1)//100 or bound(base,record["x"],k+1)>LIMIT) and
       record["status"]==("certified" if k else "no certificate"))
