"""Local state-vector simulation and score distillation. No quantum service or label fitting."""
import math
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from audit.paths import OUT

PAIRS = dict(sampling=('obs_n','obs_span'),quality=('obs_0_relerr','obs_1_relerr'),
             colour=('shape_colour_first','shape_colour_med'),
             evolution=('shape_change4','shape_change5'),
             width=('shape_0_peak_width','shape_1_peak_width'),
             decline=('shape_0_early','shape_1_early'))
N = len(PAIRS)
BITS = (np.arange(2**N)[:,None] >> np.arange(N)) & 1
CZ = (-1.)**(BITS*np.roll(BITS,1,axis=1)).sum(1)
# RZ(pi/4) on each wire, dropping the global phase.
PHASE = np.exp(1j*np.pi/4*BITS.sum(1))
def states(x,entangle=True):
    """Wire 0 is the low bit. RY(pi/2+u), phase, ring CZ, RY(v)."""
    u,v = x[:,:,0],x[:,:,1]
    a = np.ones((len(x),1))
    for angle in (np.pi/2+u).T:
        a = np.concatenate([a*np.cos(angle[:,None]/2),a*np.sin(angle[:,None]/2)],axis=1)
    a = a*(PHASE*CZ if entangle else PHASE)
    for i,angle in enumerate(v.T):
        b = a.reshape(len(x),-1,2,1<<i)
        c,s = np.cos(angle[:,None,None]/2),np.sin(angle[:,None,None]/2)
        l,r = b[:,:,0,:].copy(),b[:,:,1,:].copy()
        b[:,:,0,:],b[:,:,1,:] = c*l-s*r,s*l+c*r
    np.testing.assert_allclose((abs(a)**2).sum(1),1,atol=1e-12,rtol=0)
    return a

def scale(train,test):
    # Robust scaling of each input by training quartiles. Missing has a distinct angle.
    stats = train.quantile([.25,.5,.75])
    med = stats.loc[.5]
    span = (stats.loc[.75]-stats.loc[.25]).replace(0,1.)
    def code(x):
        angles = ((x-med)/span).clip(-2,2).fillna(-3)*.45
        return angles.to_numpy(float).reshape(len(x),N,2)
    return code(train),code(test),med,span

def ridge(k,y):
    base = y.mean()
    return base,solve(k+.1*np.eye(len(k)),y-base,assume_a='pos')

def quantum_fit(x,y,entangle):
    train = states(x,entangle)
    base,alpha = ridge(abs(train@train.conj().T)**2,y)
    observable = (train.conj().T*alpha)@train
    def predict(z):
        a = states(z,entangle)
        return base+((a@observable)*a.conj()).sum(1).real
    np.testing.assert_allclose(predict(x[:12]),base+abs(train[:12]@train.conj().T)**2@alpha,atol=1e-11)
    return predict,train

def explain(predict,z):
    # Exact interventional Shapley values at a fixed all-median reference.
    values = np.empty((len(z),len(BITS)))
    for m,mask in enumerate(BITS):
        values[:,m] = predict(z*mask[None,:,None])
    phi = np.zeros((len(z),N))
    for j in range(N):
        for k in np.flatnonzero(BITS[:,j]==0):
            phi[:,j] += (values[:,k+(1<<j)]-values[:,k])/(N*math.comb(N-1,int(BITS[k].sum())))
    np.testing.assert_allclose(phi.sum(1)+values[:,0],values[:,-1],atol=1e-12,rtol=0)
    return values[:,0],values[:,-1],phi

def main():
    teachers = pd.read_csv(OUT/'teachers.csv',index_col='parent',float_precision='round_trip')
    orig = pd.read_csv('results/predictions.csv',float_precision='round_trip')
    v = pd.read_parquet('data/views.parquet')
    v = v[v.view=='base'].set_index('parent')
    cols = [c for pair in PAIRS.values() for c in pair]
    frames,stats,scales = [],[],[]
    for s,t in teachers.groupby('survey'):
        later = orig[orig.panel==s].set_index('parent')
        assert t.index.is_unique and later.index.is_unique and t.index.intersection(later.index).empty
        x,z,med,span = scale(v.loc[t.index,cols],v.loc[later.index,cols])
        scales.append(pd.DataFrame(dict(survey=s,median=med,scale=span)))
        y = t.teacher.to_numpy()
        out = pd.DataFrame(index=later.index)
        predict,train = quantum_fit(x,y,True)
        ref,pred,phi = explain(predict,z)
        out['q_reference'],out['q_score'] = ref,pred
        for j,key in enumerate(PAIRS):
            out['shap_'+key] = phi[:,j]
        out['q_residual'] = later.OANet-pred
        out['q_missing'] = np.sum(z < -1.,axis=(1,2))
        out['q_dominant'] = np.array(list(PAIRS))[np.argmax(abs(phi),axis=1)]
        # Label-free nearest earlier object in feature-state geometry.
        similarities = abs(states(z)@train.conj().T)**2
        near = similarities.argmax(axis=1)
        out['q_nearest'] = t.index[near]
        out['q_similarity'] = similarities.max(axis=1)
        out['q_neighbour_teacher'] = y[near]
        out['product'] = quantum_fit(x,y,False)[0](z)
        flat = x.reshape(len(x),-1)
        rbf = lambda a: np.exp(-cdist(a,flat,'sqeuclidean')/4)
        intercept,alpha = ridge(rbf(flat),y)
        out['radial'] = intercept+rbf(z.reshape(len(z),-1))@alpha
        out['constant'] = y.mean()
        selected = later.groupby('year').OANet.rank(method='max',ascending=False)<=10
        for method in ['constant','radial','product','q_score']:
            for group,mask in [('all',np.ones(len(out),bool)),('annual',selected),('sparse',later['sparse']),('failed',later.failed)]:
                a = later.OANet[mask].to_numpy()
                b = out.loc[mask,method].to_numpy()
                err = b-a
                stats.append(dict(survey=s,method=method,subset=group,n=len(a),mae=np.mean(abs(err)),
                    rmse=np.mean(err**2)**.5,r2=1-np.sum(err**2)/np.sum((a-a.mean())**2),
                    spearman=spearmanr(a,b).statistic if np.ptp(b)>0 else np.nan,
                    outside_unit=int(((b<0)|(b>1)).sum()),within_002=int((abs(err)<=.02).sum())))
        frames.append(out)
        print(s,'quantum and classical controls complete',flush=True)
    pd.concat(frames).to_csv(OUT/'quantum.csv',index_label='parent',float_format='%.12g')
    pd.concat(scales).to_csv(OUT/'scales.csv',index_label='measurement')
    pd.DataFrame(stats).to_csv(OUT/'fidelity.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
