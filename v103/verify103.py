"""Post-seal audit of fold membership, cutoffs, availability and candidate reconstruction."""
from core103 import *
from cal103 import key,candidate,raw_data,roles,fitcal,applycal,thresholds,decide
from itertools import combinations
def main():
    print("Locked",checkseal(),"inputs")
    h,x,y,tr,te,f=roster()
    q=h.Q_D.values
    original=h.original.values
    fits=pd.read_csv(R/"fits.csv")
    pairs=[()]+[(k,) for k in range(5)]+list(combinations(range(5),2))
    for item in tasks():
        fam,pop,view=item
        df=fits[fits.name==sname(*item)]
        assert len(df)==48
        for n,excluded in enumerate(pairs):
            t=tr[~np.isin(f[tr],excluded)]
            if pop=="original":t=t[original[t]]
            for r in df[df.exclusion==n].itertuples():
                j=t if r.branch=="pool" else t[q[t]==(r.branch=="well")]
                assert len(j)==r.n and sum(y[j]==2)==r.Ibc
                assert not np.isin(f[j],excluded).any()
                assert r.train_hash==hashlib.sha256("|".join(h.index[j]).encode()).hexdigest()
                assert r.fallback==(min(r.Ia,r.II,r.Ibc)<25 and r.branch!="pool")
    log=pd.read_csv(R/"calibration_fits.csv",float_precision="round_trip")
    valid=h.ok_gr.values[np.r_[tr,te]]
    z=h.redshift.gt(0).values[np.r_[tr,te]]
    with np.load(R/"forecast.npz",allow_pickle=False) as a:
        p,d,keys=a["p"],a["d"],a["keys"]
    assert len(log)==6*len(keys) and len(set(keys))==len(keys)
    assert np.array_equal((d>=0),np.broadcast_to(valid,d.shape))
    assert np.isnan(p[:,~valid]).all() and np.allclose(p[:,valid].sum(2),1.)
    allq=q[np.r_[tr,te]]
    fmap=np.r_[f[tr],np.full(len(te),-1)]
    cut=log.set_index(["key","outer"])
    for i,k in enumerate(keys):
        fam,pop,view,route,method,rule,source=k.split("__")
        if view!="blind":
            b=key(fam,pop,"blind",route,method,rule,source)
            j=list(keys).index(b)
            assert np.array_equal(d[i,~z],d[j,~z]) and np.allclose(p[i,~z],p[j,~z],equal_nan=True)
        for outer in range(-1,5):
            u=(fmap==outer)&valid
            if view!="blind":u&=z
            row=cut.loc[(k,outer)]
            assert np.array_equal(d[i,u],decide(p[i,u],allq[u],[row.t_sparse,row.t_well]))
    for fam in D["families"]:
        saved=raw_data((fam,"preserve","blind"),h,tr,te)
        for b,k in enumerate([key(fam),candidate(fam)]):
            method=k.split("__")[4]
            rule=k.split("__")[5]
            which=list(keys).index(k)
            for outer in range(-1,5):
                c,t=roles(f[tr],outer)
                assert not (c&t).any()
                u=(fmap==outer)&valid
                model=saved["oof"][b] if outer==-1 else saved["inner"][outer,b]
                base=saved["later"][b,h.ok_gr.values[te]] if outer==-1 else saved["oof"][b,f[tr]==outer]
                par=fitcal(model[c],y[tr[c]],q[tr[c]],method)
                lim=thresholds(applycal(model[t],q[tr[t]],method,par),y[tr[t]],q[tr[t]])[rule]
                pred=applycal(base,allq[u],method,par)
                assert np.allclose(pred,p[which,u],rtol=0,atol=1.e-10)
                assert np.array_equal(decide(pred,allq[u],lim),d[which,u])
    # No later truths are needed for this audit.
    assert (y[te]==-1).all()
    print("Verified",len(fits),"fit roles,",len(keys),"policies,",len(log),"decision fits and 24 primary fold reconstructions")
if __name__=="__main__":main()
