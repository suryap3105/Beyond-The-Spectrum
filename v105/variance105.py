"""Descriptive complete orthogonal decomposition on the balanced full-support blind factorial."""
from math105 import *
def main():
    locked(R/"plan.json")
    factors=COLUMNS[:-1]
    dims=tuple(len(D[k]) for k in LEVELS[:-1])
    n=len(dims)
    assert np.prod(dims)==576 and all(POL[3*i]==tuple(u)+(0,) for i,u in enumerate(np.ndindex(dims)))
    fields=["AP","low","recall","FPR","macro_F1","loss","balanced","brier","ECE"]
    rows=[];contrasts=[]
    def decompose(x,mode,rep):
        assert x.shape==(576,len(fields)) and np.isfinite(x).all()
        z=x.reshape(dims+(len(fields),))
        denom=z.var(axis=tuple(range(n)))
        co=np.zeros((2**n,len(fields)))
        for t in range(1,2**n):
            keep=tuple(i for i in range(n) if t&(1<<i))
            collapse=tuple(i for i in range(n) if i not in keep)
            m=z.mean(axis=collapse)
            co[t]=m.reshape(-1,len(fields)).var(0)
            if len(keep)==1:
                i=keep[0]
                for l in range(1,dims[i]):
                    contrasts.append(dict(mode=mode,rep=rep,factor=factors[i],level=D[LEVELS[i]][l],ref=D[LEVELS[i]][0],
                                     **dict(zip(fields,m[l]-m[0]))))
        # Invert the sums of all lower-order terms contained in each subset.
        for i in range(n):
            on=np.flatnonzero(np.arange(2**n)&(1<<i))
            co[on]-=co[on^(1<<i)]
        assert co.min()>-1e-10
        co=np.maximum(0,co)
        assert np.allclose(co.sum(0),denom,rtol=1e-8,atol=1.e-10)
        share=np.divide(co,denom,out=np.full_like(co,np.nan),where=denom>1e-14)
        for t in range(1,2**n):
            names=[factors[i] for i in range(n) if t&(1<<i)]
            rows.append(dict(mode=mode,rep=rep,order=len(names),term=" × ".join(names),**dict(zip(fields,share[t]))))
    g=pd.read_csv(DEV/"full_grid.csv",float_precision="round_trip").query("group=='original'").sort_values("policy_id").iloc[::3]
    assert np.array_equal(g.policy_id,np.arange(0,len(POL),3)) and (g.coverage==1.).all()
    decompose(g[fields].values,"pooled",-1)
    for mode,num in [("outer",5),("boot",25)]:
        for i in range(num):
            with np.load(F/f"{mode}_{i:03}.npz") as bank:
                x=bank["metrics"][::3,0]
                assert np.all(x[:,METRICS.index("coverage")]==1.)
                decompose(x[:,[METRICS.index(k) for k in fields]],mode,i)
    df=pd.DataFrame(rows)
    df.to_csv(R/"variance_shares.csv",index=False,encoding="utf-8")
    pd.DataFrame(contrasts).to_csv(R/"variation_contrasts.csv",index=False)
    for m in ["AP","recall"]:
        d=df.query("mode=='pooled'").nlargest(6,m)[["term",m]]
        print(d.round(4).to_string(index=False),flush=True)
        print(df.query("mode=='boot' and order==1").groupby('rep')[m].idxmax().map(df.term).value_counts().to_string())
if __name__=="__main__":main()
