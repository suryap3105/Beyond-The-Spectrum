"""Counterexample to transport beyond the common-risk assumption and exact unequal-host confidence check."""
from stats5 import *

def heterogeneous():
    rows=[]
    for n in (1500,3000,6000):
        blocks=hist(layout(n,"unequal")[0])
        b,m=max(blocks)
        risk=CEIL*n/(b*m)
        assert risk<1
        for method in METHODS:
            k=rank(n,"unequal",method)
            # At a fixed score boundary, only largest hosts can exceed. Keep the weighted mean at the ceiling.
            prob=binom.cdf((k-1)//b,m,risk) if k else None
            rows.append(dict(n=n,method=method,rank=k,active_hosts=m,host_size=b,risk_large=risk,
                        risk_other=0,event_mean=risk*m*b/n,tail=prob,exceeds_allocation=None if not k else prob>A))
    return rows

def tail_grid():
    rows=[]
    for n in (180,2200):
        for pattern in ([1,2,3],[1,1,1,2,4,10],[1,10,20]):
            blocks=hist(groups(n,pattern))
            for u in (0,2,10):
                cap=max(blocks)[0]+u
                for p in (.001,.01,CEIL,.083,.18,.5,.7,.95,.999):
                    # Exact distribution of number of successes among resolved events.
                    prob=np.ones(1)
                    for b,m in blocks:
                        pmf=np.zeros(b*m+1)
                        pmf[::b]=binom.pmf(np.arange(m+1),m,p)
                        prob=np.convolve(prob,pmf)
                    assert len(prob)==n+1 and abs(prob.sum()-1)<1e-10
                    miss=[]
                    for upper in (False,True):
                        target=(n*p+int(upper)*u)/(n+u)
                        # Endpoint is monotone in count. Search first lower > target or first upper >= target.
                        left,right=0,n+1
                        while left<right:
                            mid=(left+right)//2
                            bound=v.envelope(mid,n,u,cap,v.P["qualification_error"]/8,upper)
                            if (bound>=target if upper else bound>target):right=mid
                            else:left=mid+1
                        miss.append(prob[:left].sum() if upper else prob[left:].sum())
                    assert max(miss)<=v.P["qualification_error"]/8+1e-12
                    rows.append(dict(resolved=n,blocks=str(blocks),unknown=u,p=p,lower_miss=miss[0],upper_miss=miss[1]))
    return rows
def run(out):
    check()
    out.mkdir()
    write(out,"heterogeneous.csv",heterogeneous())
    write(out,"unequal_intervals.csv",tail_grid())
if __name__=="__main__":run(D/"challenge")
