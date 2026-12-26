"""One-way sparse query to dense training template edges. No labels or test-to-test edges in the projection."""
from base_g import *
from numba import prange,set_num_threads,config
import math
from scipy.special import logsumexp
set_num_threads(min(3,config.NUMBA_NUM_THREADS))
@njit(cache=True,inline='always')
def interp(v,t,b):
    if t<=-60:return 0.
    s=t+60.;j=int(s)
    return v[b,j]+(s-j)*(v[b,j+1]-v[b,j])
@njit(cache=True,inline='always')
def evidence(x):
    # Probability of being below a 5-sigma limiting flux. Clip severe deviations for numerical stability.
    if x>5.:return 0.
    if x< -9.:return -44.
    return math.log(.5*math.erfc(-x*.7071067811865476))
@njit(cache=True,nogil=True)
def project(q,n,l,nl,m,v,only):
    # Last five bits are color coupling, observed errors, template variance, phase average, censoring.
    p=len(m);out=np.empty((p,32),np.float32)
    peak=max(q[:n,2].max(),1.);floor=(.10*peak)**2
    referr=np.median(q[:n,3])**2+floor
    w=np.zeros((2,n))
    for i in range(n):
        w[0,i]=1./referr;w[1,i]=1./(q[i,3]**2+floor)
    x=np.empty(n);e=np.empty(n);u=np.empty(nl)
    lo=3 if only else 0
    for r in range(p):
        totals=np.zeros((8,2));best=np.full((8,2),-1.e9)
        for delta in range(-24,25,2):
            for i in range(n):
                t=q[i,0]-delta;b=int(q[i,1]);x[i]=interp(m[r],t,b);e[i]=interp(v[r],t,b)
            for i in range(nl):
                u[i]=5*interp(m[r],l[i,0]-delta,int(l[i,1]))/l[i,2]
            for err in range(int(only),2):
                g=0.;rr=0.;gg=0.;r2=0.
                for i in range(n):
                    z=w[err,i]*x[i]
                    if q[i,1]==0:g+=z*q[i,2];gg+=z*x[i]
                    else:rr+=z*q[i,2];r2+=z*x[i]
                # Profile amplitude at the measured error scale. Do not obtain color by filling in an absent band.
                for tie in range(int(only),2):
                    if tie:
                        a=min(4*peak,max(0.,(g+rr)/(gg+r2+1.e-12)));b=a
                    else:
                        a=min(4*peak,max(0.,g/(gg+1.e-12)));b=min(4*peak,max(0.,rr/(r2+1.e-12)))
                    cost=0.;extra=0.
                    for i in range(n):
                        amp=a if q[i,1]==0 else b
                        res=(q[i,2]-amp*x[i])**2*w[err,i]
                        factor=1+amp*amp*e[i]*w[err,i]
                        cost+=res;extra+=res/factor+math.log(factor)
                    penalty=0.
                    for i in range(nl):
                        amp=a if l[i,1]==0 else b
                        penalty+=evidence(5.-amp*u[i])
                    for spread in range(int(only),2):
                        key=4*tie+2*err+spread
                        val=-.5*(extra if spread else cost)
                        for haslimit in range(int(only),2):
                            f=max(-200.,val+haslimit*penalty)
                            best[key,haslimit]=max(best[key,haslimit],f)
                            totals[key,haslimit]+=math.exp(f)
        if only:
            out[r,:]=0.;out[r,31]=math.log(totals[7,1]/25)
        else:
            for j in range(8):
                for u0 in range(2):
                    out[r,4*j+u0]=best[j,u0]
                    out[r,4*j+2+u0]=math.log(totals[j,u0]/25)
    return out
@njit(cache=True,parallel=True)
def batch(d,n,l,nl,m,v,only):
    out=np.empty((len(n),len(m),32 if not only else 1),np.float32)
    for i in prange(len(n)):
        a=project(d[i],n[i],l[i],nl[i],m,v,only)
        if only:out[i,:,0]=a[:,31]
        else:out[i]=a
    return out
def pool(edge,labels,tau):
    # Mean kernel in each class. The temperature controls concentration, not class prior.
    out=[];ess=[]
    for j in range(3):
        a=edge[:,labels==j].astype(float)/tau
        assert a.shape[1]>0
        z=logsumexp(a,axis=1)
        out.append(tau*(z-np.log(a.shape[1])))
        ess.append(np.exp(2*z-logsumexp(2*a,axis=1)))
    return np.stack(out,-1),np.stack(ess,-1)
def profiles():
    f=np.load(D/'profiles.npz')
    return f['parent'],f['mean'],f['var']
def references(lib,tr):
    p,m,v=lib
    j=np.searchsorted(p,tr)
    assert np.array_equal(p[j],tr)
    return m[j],v[j]
def main():
    check()
    h,y,sp,ref=load();lib=profiles()
    q=np.load(D/'queries.npz')
    assert np.array_equal(q['ids'],h.index[sp])
    d,n,l,nl,ok=[q[s] for s in ['d','count','lim','nl','ok']]
    report=[]
    for k in range(5):
        start=time.time()
        tr,parts=get_roles(h,k)
        _,ca,th,te=[a[ok[a]] for a in parts];idx=np.r_[ca,th,te]
        assert not np.isin(np.flatnonzero(sp)[idx],tr).any() and not sp[tr].any()
        m,v=references(lib,tr)
        edge=batch(d[idx],n[idx],l[idx],nl[idx],m,v,False)
        assert np.isfinite(edge).all()
        vals=[];eff=[]
        for temp in [4.,1.]:
            a,b=pool(edge,y[tr],temp);vals.append(a);eff.append(b)
        scores=np.stack(vals,axis=2).reshape(len(idx),64,3)
        ess=np.stack(eff,axis=2).reshape(len(idx),64,3)
        rng=np.random.default_rng(21700+k)
        sham,sham_ess=pool(edge[:,:,-1],rng.permutation(y[tr]),1.)
        np.savez_compressed(D/f'edges{k}.npz',idx=idx,tr=tr,scores=scores,ess=ess,sham=sham,sham_ess=sham_ess,primary=edge[:,:,-1])
        for j in range(3):
            for ix in (62,63):
                v=ess[-len(te):,ix,j]
                report.append(dict(fold=k,kind=['diffuse','selective'][ix-62],class_name=B.cls[j],n_refs=sum(y[tr]==j),n_test=len(te),median_effective=np.median(v),near_single=sum(v<2)))
        print('Fold',k,'query x reference',edge.shape[:2],round(time.time()-start,1),'s',flush=True)
    print(table(report,'concentration').groupby(['kind','class_name']).median(numeric_only=True))
if __name__=='__main__':main()
