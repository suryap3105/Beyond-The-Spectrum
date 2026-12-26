"""Reconstruct the locked B offsets and make genuinely nested training scores."""
from common7 import *
sys.path.insert(0,str(R/"v10_n6"))
from tail6 import fit
cols="cc_logit env_logit logn logspan logsnr colour missing_colour colour_err phase_sd pairs fade missing_dm15 cc_unc env_unc intercept".split()
def design(cc,env,aux):
    return np.c_[logit(cc.clip(.001,.999)),logit(env.clip(.001,.999)),aux,
                 np.sqrt(cc*(1-cc)),np.sqrt(env*(1-env))]
def balanced(v,h,y,tr,test,w):
    z=v[tr]
    mu=z.mean(axis=0)
    sd=np.maximum(z.std(axis=0),.1)
    x=np.c_[((v-mu)/sd).clip(-4,4),np.ones(len(v))]
    t=y[tr].astype(float)
    if not t.any() or t.all():coef=np.zeros(x.shape[1])
    else:
        weights=w*np.where(t,len(t)/(2*t.sum()),len(t)/(2*(1-t).sum()))
        coef=fit(x[tr],t,h[tr],weights,6.)
    return x[test]*coef,mu,sd,coef

def components(nested=False):
    p,_,_=populations()
    dev=p.role.eq("crossfit").to_numpy()
    ext=p.role.eq("external").to_numpy()
    rot=p.fold.to_numpy()
    outer,inner=p.outer.to_numpy(),p.inner.to_numpy()
    y=np.zeros(len(p),bool)
    y[dev]=read(V/"roles.csv").loc[p.index[dev],"truth"].eq("Ibc")
    assert set(inner[dev])=={0,1,2} and set(outer[dev])==set(range(4))
    assert not set(p.parent[dev]) & set(p.parent[~dev].dropna())
    x=read(B/"static_inputs.csv.gz").loc[p.index]
    usable=(x.sn3.ge(2)&x.nights.ge(2)).to_numpy()
    aux=read(B/"residual_inputs.csv.gz").loc[p.index].to_numpy()
    hi=read(V/"H_oof.csv").score.reindex(p.index).to_numpy(copy=True)
    extH=pd.concat([pd.read_csv(V/"historical_H.csv.gz"),pd.read_csv(T/"H_external.csv.gz")])
    archive=extH.pivot(index="oid",columns="rotation",values="Ibc").loc[p.index[ext]]
    raw=pd.read_csv(B/"scores.csv.gz",usecols=["oid","seed","CC_raw","env_raw","H","half_balanced"])
    for seed,g in raw.groupby("seed"):
        row=g.set_index("oid").loc[p.index]
        v=design(row.CC_raw.to_numpy(),row.env_raw.to_numpy(),aux)
        rng=np.random.default_rng(seed)
        rng.choice(3059,3059)
        exact=np.zeros(len(p))
        for k in range(5):
            hi[ext]=archive[k]
            supported=usable&np.isfinite(hi)
            h=np.where(np.isfinite(hi),logit(hi.clip(.0001,.9999)),-12)
            group=dev&(rot==k)
            for j in range(5):
                tr=np.flatnonzero(group&(outer!=j))
                te=np.flatnonzero(group&(outer==j) if j<4 else ((rot==k)&~dev)|ext)
                assert not np.intersect1d(tr,te).size
                inner_score=h[tr].copy() if nested else None
                for b in range(3):
                    val=inner[tr]==b
                    ii=tr[~val]
                    assert not np.intersect1d(ii,tr[val]).size and not np.intersect1d(ii,te).size
                    if y[ii].any() and not y[ii].all():
                        w=rng.exponential(size=len(ii))
                        if nested:
                            c=balanced(v,h,y,ii,tr[val],w)[0]
                            inner_score[val]+=.5*c.sum(1).clip(-3,3)*supported[tr[val]]
                assert y[tr].any() and not y[tr].all()
                c,mu,sd,coef=balanced(v,h,y,tr,te,rng.exponential(size=len(tr)))
                c[~supported[te]]=0
                pred=h[te]+.5*c.sum(1).clip(-3,3)
                exact[te]+=pred*np.where(ext[te],.2,1.)
                yield seed,k,j,tr,te,h[te],c,inner_score,(mu,sd,coef),supported[te]
        np.testing.assert_allclose(exact,row.half_balanced,atol=2.e-8,rtol=1.e-7)
