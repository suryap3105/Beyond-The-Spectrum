"""Ascending NP order statistic with strict exceedance and no evaluation-label inputs."""
import math
import numpy as np
from scipy.stats import binom
ALPHA=.0075
DELTA=.05
def minimum(alpha=ALPHA,delta=DELTA):
    if not (0<alpha<1 and 0<delta<1):raise ValueError('Probabilities must be interior')
    return math.ceil(math.log(delta)/math.log1p(-alpha))
def bound(n,k,alpha=ALPHA):
    return float(binom.sf(k-1,n,1-alpha))
def rank(n,alpha=ALPHA,delta=DELTA):
    if n<minimum(alpha,delta):return None
    lo,hi=1,n
    while lo<hi:
        mid=(lo+hi)//2
        if bound(n,mid,alpha)<=delta:hi=mid
        else:lo=mid+1
    assert bound(n,lo,alpha)<=delta and (lo==1 or bound(n,lo-1,alpha)>delta)
    return lo
def calibrate(scores,alpha=ALPHA,delta=DELTA):
    a=np.asarray(scores,float)
    if a.ndim!=1 or not np.isfinite(a).all():raise ValueError('Need one finite score per independent control')
    n=len(a)
    k=rank(n,alpha,delta)
    if k is None:return dict(n=n,rank=None,threshold=None,bound=None)
    tau=float(np.partition(a,k-1)[k-1])
    return dict(n=n,rank=k,threshold=tau,bound=bound(n,k,alpha))
def decisions(scores,admit,caution,threshold):
    s=np.asarray(scores)
    if not np.isfinite(s).all():raise ValueError('Missing scores')
    auto=(s>threshold) if threshold is not None else np.zeros(len(s),bool)
    if np.any(auto&~admit):raise ValueError('Gate bypass')
    return np.where(auto,'automatic',np.where(admit|caution,'uncertain','not_selected'))

