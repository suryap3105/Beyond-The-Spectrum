"""Invariants for future comparisons and continuity repair for the V10.4J consistency check."""
from math_m import *
from base_l import logits
from policy_l import correction
def continuous(p,shift):
    # A vanishing cross-check must have a vanishing effect on the broad decision.
    base=logits(p);u=base[:,0]+shift[:,0];v=base[:,1]+shift[:,1]
    implied=shift[:,0]+np.logaddexp(0,-base[:,1])-np.logaddexp(0,-v)
    u+=.5*np.tanh(abs(shift[:,2]))*(shift[:,2]-implied)
    a=expit(u);b=expit(v);q=np.c_[1-a,a*(1-b),a*b]
    same=~shift.any(axis=1);q[same]=p[same]
    return q
def valid_score(w,expected):
    assert w.shape==(len(expected),4)
    assert np.array_equal(w[:,3]>=0,expected)
    assert np.isin(w[:,3],[-1,0,1,2]).all() and np.isnan(w[~expected,:3]).all()
    q=w[expected,:3];assert np.isfinite(q).all() and np.all((q>=0)&(q<=1))
    np.testing.assert_allclose(q.sum(1),1,atol=1.e-8)
def lineage(h,trace):
    for k in range(5):
        tr,ca,th,te=roles(h,k);a=trace[trace.fold==k]
        parents=set(a.oid)
        if 'partner' in a:parents.update(a.partner.dropna())
        assert parents<=set(h.index[tr])
        assert not parents.intersection(h.index[np.r_[ca,th,te]])
        assert (a['count' if 'count' in a else 'n']>=1).all()
def repair(p):
    y0=np.load(L/'pred.npz');assert np.array_equal(y0['ids'],p.index)
    b=y0['H__control'];ok=b[:,3]>=0;g=pd.read_csv(L/'shifts.csv',float_precision='round_trip').set_index('oid').loc[p.index[ok]]
    shift=g[['CC_Ia','Ibc_II','Ibc_Ia']].to_numpy()
    q=b[ok,:3];old=correction(q,shift,np.ones(3),'111')
    np.testing.assert_allclose(old,y0['H__11111'][ok,:3],atol=1.e-8)
    probe=shift.copy();probe[:,2]=0
    tiny=probe.copy();tiny[:,2]=1.e-10
    jumps=[]
    for tag,func in [('old',lambda p,s:correction(p,s,np.ones(3),'111')),('smooth',continuous)]:
        gap=np.max(abs(func(q,tiny)-func(q,probe)),axis=1)
        jumps.append(dict(method=tag,epsilon=1.e-10,median=np.median(gap),maximum=gap.max(),over_1pp=sum(gap>.01)))
    assert jumps[1]['maximum']<1.e-8 and jumps[0]['maximum']>.01
    new=continuous(q,shift);frozen=np.load(J/'frozen.npz')
    z=b.copy();z[ok]=decide(new,np.array([float(frozen['cut'+str(k)]) for k in p.fold.to_numpy()[ok]]))
    table(jumps,'continuity');return z
def empirical(h,y,sp):
    a=csv('kernels');groups=[]
    # This summary uses only held-out predictions, with one contribution per parent.
    for method,v in a.groupby('method'):
        for tag,q in [('all',v),('Ibc',v[v.Ibc])]:
            groups.append(dict(method=method,subset=tag,n=q.oid.nunique(),one=q.one.mean(),two=q.two.mean(),nll=q.nll.mean(),mae=q.mae.mean()))
    table(groups,'kernel_quality')
def main():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];m=len(t)
    v=repair(p);empirical(h,y,sp)
    lineage(h,csv('parents'));lineage(h,csv('refit_parents'))
    counts=csv('resampling')
    assert len(counts)==405
    agg=[]
    for (seed,k,mode),q in counts.groupby(['seed','fold','mode']):
        tr=roles(h,k)[0];expected=np.bincount(y[tr]);assert np.array_equal(q.sort_values('label').parents,expected)
        if mode not in ['natural','weighted','half']:assert np.all(q.after==max(expected))
    for (mode,c),a in counts[counts.seed==71].groupby(['mode','label']):
        agg.append(dict(mode=mode,label=c,orig=a.parents.sum(),aug=a.after.sum(),new=(a.after-a.parents).sum(),conflicts=a.artifact.sum(),min_effective=a.ess.min(),max_copies=a.max_copies.max(),difficulty=a.hardness.mean()))
    table(agg,'balance')
    np.savez_compressed(D/'smooth.npz',ids=p.index.to_numpy(str),smooth=v)
    print(csv('continuity'));print(csv('kernel_quality'))
if __name__=='__main__':main()
