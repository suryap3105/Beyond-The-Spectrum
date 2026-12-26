"""Independent numerical checks, not third-party sign-off. Equal perfectly dependent host blocks."""
from joint import design
from base4 import *
from scipy.stats import binom
from scipy.optimize import brentq
import math

def invert(k,n,b,tail,upper):
    if not upper:return 1-invert(n-k,n,b,tail,True)
    if k==n:return 1.
    if k==0:return -math.expm1(math.log(tail)*b/n)
    x=k/n
    # Solve on the log survivor scale for endpoints that round to exactly one.
    def delta(y):
        return n*(x*(math.log(x)-math.log(-math.expm1(-y)))+
                  (1-x)*(math.log1p(-x)+y))/b+math.log(tail)
    return -math.expm1(-brentq(delta,-math.log1p(-x),1.e4,xtol=1e-14))

def rank_audit():
    rows=[]
    for n in (1500,3000,6000):
        for b in (1,2,3,5,10,20):
            z=design.plan(n,0,b)
            alpha=design.P["calibration_error"]/2
            target=(n+1)//100
            accepted=[k for k in range(1,target+1) if invert(k-1,n,b,alpha,True)<=design.LIMIT]
            rank=max(accepted,default=0)
            assert rank==z["rank"]
            # With perfect within-block dependence at the nominal ceiling, event counts are multiples of b.
            tail=lambda k:binom.cdf((k-1)//b,n//b,design.LIMIT)
            if rank:assert tail(rank)<=alpha
            rows.append(dict(n=n,block=b,rank=rank,nominal=target,nominal_tail=tail(target),
                             selected_tail=tail(rank) if rank else None))
    return rows

def endpoint_test():
    rows=[]
    # Distinct grid of risk probabilities in the resolved population. Exact sum across possible host counts.
    for n in (100,180,2200):
        for b in (1,2,5,10,20):
            for u in (0,2,10):
                cap=min(n,b+u);m=n//b
                alpha=design.P["qualification_error"]/8
                k=np.arange(m+1)
                lo=np.array([invert(j*b,n,cap,alpha,False) for j in k])
                hi=np.array([invert(j*b,n,cap,alpha,True) for j in k])
                for j in [0,1,m//2,m-1,m]:
                    assert np.isclose(design.envelope(j*b,n,u,b+u,alpha,False),n*lo[j]/(n+u),rtol=0,atol=2e-12)
                    assert np.isclose(design.envelope(j*b,n,u,b+u,alpha,True),(n*hi[j]+u)/(n+u),rtol=0,atol=2e-12)
                # Worst unknown contribution for lower and upper limits respectively is zero and one.
                for p in (.001,.01,32/1410,.083,.18,.5,.7,.95,.999):
                    mass=binom.pmf(k,m,p)
                    a=mass[lo>p+1e-12].sum();z=mass[hi<p-1e-12].sum()
                    assert max(a,z)<=alpha+1e-10
                    rows.append(dict(resolved=n,unknown=u,block=b,truth=p,miss_lower=a,miss_upper=z))
    return rows

def run(out):
    p=design.P
    assert 2*p["calibration_error"]/2+8*p["qualification_error"]/8<=.05+1e-12
    r=rank_audit();e=endpoint_test()
    out.mkdir()
    write(out/"rank.csv",r);write(out/"tails.csv",e)
    print("Checked ranks",len(r),"tails",len(e)*2,"max",max(max(v["miss_lower"],v["miss_upper"]) for v in e))

if __name__=="__main__":run(Path(sys.argv[1]))
