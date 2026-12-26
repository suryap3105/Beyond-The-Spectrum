"""Class-conditional interval likelihoods for rise, fall, width and near-peak colour."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
PAIRS=[(6,7),(8,9),(10,11),(21,22)]

def intervals(draws):
    result=[]
    for lo,hi in PAIRS:
        valid=~np.isnan(draws[:,lo])&~np.isnan(draws[:,hi])&(draws[:,lo]<=draws[:,hi])
        if not valid.any():result.extend([np.nan,np.nan]);continue
        # Order statistics preserve open interval endpoints (including infinity).
        n=valid.sum()//2
        result.extend(np.sort(draws[valid][:,[lo,hi]],axis=0)[n])
    return np.asarray(result)

def transform(bounds,j):
    return np.log1p(np.maximum(bounds,0)) if j<3 else bounds

def probability(b,mu,sigma):
    l,u=b.T
    return (ndtr((u-mu)/sigma)-ndtr((l-mu)/sigma)).clip(1e-10,1)

class IntervalDensity:
    def fit(self,bounds,y):
        self.params={}
        for j in range(4):
            for c in range(3):
                b=transform(bounds[y==c,2*j:2*j+2],j)
                b=b[~np.isnan(b).any(1)&(b[:,0]<b[:,1])]
                if len(b)<8:continue
                center=b[np.isfinite(b)]
                if not len(center):continue
                m=np.median(center);s=max(.25,np.std(center))
                def loss(v):
                    return -np.log(probability(b,v[0],np.exp(v[1]))).sum()+.5*((v[0]-m)/s)**2+.5*(v[1]-np.log(s))**2
                sol=minimize(loss,[m,np.log(s)],bounds=[(m-6*s,m+6*s),(-3,3)])
                self.params[j,c]=(sol.x[0],np.exp(sol.x[1]))
        return self
    def features(self,bounds):
        x=np.full((len(bounds),12),np.nan)
        for (j,c),(m,s) in self.params.items():
            b=transform(bounds[:,2*j:2*j+2],j)
            taken=~np.isnan(b).any(1)&(b[:,0]<b[:,1])
            x[taken,3*j+c]=np.log(probability(b[taken],m,s))
        return x
