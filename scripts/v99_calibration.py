"""Natural-prior correction followed by a temperature and identifiable regularized intercepts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from v98_heads import calibrate,apply_calibration

def corrected(p,effective,target):
    return np.log(np.clip(p,1e-12,1))+np.log(np.clip(target,1e-12,1))-np.log(np.clip(effective,1e-12,1))

def fit(p,y,effective,prior_aware):
    target=(np.bincount(y,minlength=3)+.5)/(len(y)+1.5)
    if not prior_aware:return dict(temp=calibrate(p,y),bias=np.zeros(3),target=target,correct=False)
    logits=corrected(p,effective,target)
    def objective(v):
        bias=np.array([v[1],v[2],-v[1]-v[2]])
        values=softmax(logits/np.exp(v[0])+bias,axis=1)
        return -np.log(values[np.arange(len(y)),y].clip(1e-12)).sum()+3*np.sum(bias*bias)+.5*v[0]**2
    opt=minimize(objective,np.zeros(3),bounds=[(np.log(.4),np.log(5)),(-2,2),(-2,2)])
    return dict(temp=np.exp(opt.x[0]),bias=np.r_[opt.x[1:],-opt.x[1:].sum()],target=target,correct=True)
def apply(p,effective,params):
    logits=corrected(p,effective,params["target"]) if params["correct"] else np.log(p.clip(1e-12))
    return softmax(logits/params["temp"]+params["bias"],axis=1)
