import numpy as np
from scipy.special import log_ndtr
from evidence.common import need

def neg_log_likelihood(observed,predicted,err,limits,systematic=0.):
    e=np.hypot(err,systematic)
    need(np.all(e>0),'invalid uncertainty')
    z=(np.asarray(observed)-predicted)/e
    return float(np.where(limits,-log_ndtr(z),.5*z**2+np.log(e)+.5*np.log(2*np.pi)).sum())

def fit_baseline(t,y,e,degree):
    if len(t)<degree+4 or min(t)>0 or max(t)<0:
        return None
    X=np.vander(t/500,degree+1,increasing=True)
    def solve(sys):
        w=1/(e**2+sys**2)
        cov=np.linalg.inv(X.T@(w[:,None]*X))
        coef=cov@(X.T@(y*w))
        return coef,cov
    coef,cov=solve(0)
    r=y-X@coef
    mad=1.4826*np.median(abs(r-np.median(r)))
    extra=float(np.sqrt(max(0,mad**2-np.median(e**2))))
    coef,cov=solve(extra)
    loss=neg_log_likelihood(y,X@coef,e,np.zeros(len(y),bool),extra)
    return coef,cov,extra,2*(degree+2)+2*loss
