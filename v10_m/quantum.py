"""Exact projected circuit, trainable rotations and finite measurement stress."""
import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sample import PLAN

BITS = (np.arange(16)[:,None] >> np.arange(3,-1,-1)) & 1
Z = 1.-2*BITS
FLIP = np.arange(16)[:,None] ^ (1 << np.arange(3,-1,-1))
W = np.ones((1,1))
for _ in range(4):
    W = np.kron(W,np.array([[1.,1.],[1.,-1.]])/np.sqrt(2))
EDGES = dict(product=[], chain=[(0,1),(1,2),(2,3)], ring=[(0,1),(1,2),(2,3),(3,0)])


def states(x,edges):
    a = np.ones((len(x),1))
    for i in range(4):
        u = x[:,i,None]/2
        a = np.stack([a*np.cos(u),a*np.sin(u)],axis=2).reshape(len(x),-1)
    for i,j in edges:
        a *= 1-2*BITS[:,i]*BITS[:,j]
    for i in range(4):
        u = x[:,4+i,None]/2
        a = a*np.cos(u)-Z[:,i]*a[:,FLIP[:,i]]*np.sin(u)
    np.testing.assert_allclose(np.sum(a*a,axis=1),1.,atol=1.e-12)
    return a


def project(a,shots=0,seed=0):
    rng = np.random.default_rng(seed)
    obs = []
    for w in (a,a@W):
        p = w*w
        if shots:
            # One joint bitstring per shot in each measurement basis.
            n = rng.multinomial(shots,p)
            obs.append(n@Z/(shots+1))  # Jeffreys posterior mean for each marginal
        else:
            obs.append(p@Z)
    return np.hstack(obs)


def align(x,y):
    v = x-x.mean(0)
    t = (y==2)*1.-np.mean(y==2)
    return np.linalg.norm(v.T@t)**2/(np.linalg.norm(v.T@v)*np.dot(t,t)+1.e-12)


def bayes(x,y):
    """Same random Fourier RBF approximation and Gaussian weight prior in each arm."""
    n = len(y)
    rng = np.random.default_rng(52)
    v = StandardScaler().fit(x[:n]).transform(x).clip(-4,4)
    omega = rng.normal(size=(8,128))/np.sqrt(8.)
    phi = np.sqrt(2./128)*np.cos(v@omega+rng.uniform(0,2*np.pi,128))
    phi = np.c_[np.ones(len(x)),phi]
    result,sd = [],[]
    for use,label in [(np.ones(n,bool),y!=0),(y!=0,y==2),(np.ones(n,bool),y==2)]:
        a = phi[:n][use]
        b = label[use].astype(float)
        beta = np.zeros(a.shape[1])
        penalty = np.diag(np.r_[.04,np.ones(128)/4])
        for _ in range(40):
            p = expit(a@beta)
            h = (a.T*(p*(1-p)))@a+penalty
            change = np.linalg.solve(h,a.T@(p-b)+penalty@beta)
            if np.max(abs(change))<1.e-7:
                break
            beta -= change
        else:
            raise RuntimeError('Laplace mode did not converge')
        t = phi[n:]
        var = (t*np.linalg.solve(h,t.T).T).sum(1)
        # Logistic-normal predictive approximation for the head log odds.
        result.append((t@beta)/np.sqrt(1+np.pi*var/8))
        sd.append(np.sqrt(var))
    return np.array(result).T,np.array(sd).T


def compare(train,y,test,k,log,out):
    x = np.vstack([train,test])
    x[x==-999] = np.nan
    n = len(y)
    x = SimpleImputer(strategy='median',add_indicator=True).fit(x[:n]).transform(x)
    x = StandardScaler().fit(x[:n]).transform(x).clip(-4,4)
    x = PCA(n_components=8,whiten=True,svd_solver='full').fit(x[:n]).transform(x).clip(-3,3)
    def run(name,v,a,b,alignment,error=0):
        ans,sd = bayes(v,y)
        log.append(dict(fold=k,arm=name,scale1=a,scale2=b,alignment=alignment,
                        direct_sd=sd[:,2].mean(),mae_projected=error))
        return name,ans
    yield run('q_rbf',x,1,1,align(x[:n],y))
    for topology,edges in EDGES.items():
        fits = []
        for a in PLAN['align_scales']:
            for b in PLAN['align_scales']:
                v = x*np.repeat([a,b],4)
                score = align(project(states(v[:n],edges)),y)
                fits.append((score,a,b))
        score,a,b = max(fits)
        angles = x*np.repeat([a,b],4)
        psi = states(angles,edges)
        q = project(psi)
        if topology=='product':
            np.testing.assert_allclose(q,np.c_[np.cos(angles[:,:4]+angles[:,4:]),
                                                np.sin(angles[:,:4]+angles[:,4:])],atol=1.e-12)
        yield run('q_'+topology,q,a,b,score)
        if topology=='ring':
            np.savez(out/f'check{k}.npz',angles=angles[[0,n-1,n,n+1]],state=psi[[0,n-1,n,n+1]],
                     observable=q[[0,n-1,n,n+1]])
            for trial in range(3):
                shot = project(psi,PLAN['shot_count'],PLAN['seed']+10*k+trial)
                yield run(f'q_shot{trial}',shot,a,b,score,np.abs(q-shot).mean())
            yield run('q_fixed',project(states(.75*x,edges)),.75,.75,
                      next(s for s,l,r in fits if l==r==.75))
