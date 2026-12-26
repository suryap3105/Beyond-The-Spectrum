"""Recompute photometry under controlled uncertainty. No outcome enters any perturbation."""
from common_h import *
from measure_c import pack
from concurrent.futures import ProcessPoolExecutor
def change(i,d,l,mode):
    d=d.copy();l=l.copy()
    rng=np.random.default_rng(104771+113*i+(MC+SHIFT).index(mode))
    if mode in MC:
        d[:,2]+=rng.normal(size=len(d))*d[:,3]
    elif mode=='shared':
        # One additive reference-flux error per filter, correlated across all visits.
        for band in (0,1):
            j=d[:,1]==band
            if j.any():d[j,2]+=rng.normal()*np.median(d[j,3])
    elif mode=='single':
        l=l[l[:,1]==d[0,1]]
        d=d[d[:,1]==d[0,1]]
    elif mode=='depth':
        # A 0.5 mag shallower sensitivity. Keep the discovery record for historical enrollment.
        scale=10**.2
        d[1:,2]+=rng.normal(size=len(d)-1)*np.sqrt(scale**2-1)*d[1:,3]
        d[1:,3]*=scale
        d=d[(np.arange(len(d))==0)|(d[:,2]>=5*d[:,3])]
        l[:,2]*=scale
    return d,l
def worker():
    global obs,dust,ids
    h,_,obs,dust=K.data()
    ids=h.index.to_numpy(str)
    obs=obs[:N]
def build(mode):
    dst=L/(mode+'.npz')
    if dst.exists():
        with np.load(dst) as b:assert b['design'].item()==markers()['design'] and np.array_equal(b['ids'],ids)
        return
    ok=np.zeros(N,bool);groups=np.full(N,-1,int);well=np.zeros(N,bool)
    with np.load(D/'features.npz') as a:
        n=sum(a[k].shape[1] for k in ['observer','measured','anchored','diagnostic'])
    x=np.full((N,n),np.nan,'f4');peak=np.full((N,69),np.nan,'f4')
    for i,(d,l) in enumerate(obs):
        u,v=change(i,d,l,mode)
        assert u[0,0]==d[0,0] and u[-1,0]<=u[0,0]+90 and (v[:,0]<0).all()
        if not B.usable(u):continue
        b=pack(u,v,dust[i])
        x[i]=np.r_[b['observer'],b['measured'],b['anchored'],b['diagnostic']]
        peak[i]=np.r_[b['gr'],b['anchored'][0]]
        well[i]=V.qd(u);ok[i]=True
        groups[i]=0 if not np.isfinite(b['measured'][0]) else 3 if well[i] else 2 if np.isfinite(b['measured'][4]) else 1
        if mode=='single':assert groups[i]==0 and np.isnan(peak[i,-1])
    assert not np.isinf(x).any() and not np.isinf(peak).any()
    write(dst,ids=ids,ok=ok,well=well,group=groups,pair_corrected=x,gr_peak=peak,**markers())
    print(mode,'supported',ok.sum(),flush=True)
def run():
    freeze()
    with ProcessPoolExecutor(4,initializer=worker) as pool:list(pool.map(build,[*MC,*SHIFT]))
    lock('measurement',[R/'design_seal.json',*[L/(m+'.npz') for m in MC+SHIFT]])
if __name__=='__main__':run()
