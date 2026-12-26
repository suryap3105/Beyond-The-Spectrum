"""Soft boundary evidence anchored to the global multiclass logits."""
import numpy as np
from scipy.special import softmax

def reconcile(p,odds,weights):
    logits=np.log(p.clip(1e-12))
    contrasts=np.array([[-1.,0.,1.],[0.,-1.,1.]])
    w=np.asarray(weights,float)
    system=np.eye(3)+contrasts.T@(w[:,None]*contrasts)
    rhs=logits+(odds*w)@contrasts
    return softmax(np.linalg.solve(system,rhs.T).T,axis=1)
