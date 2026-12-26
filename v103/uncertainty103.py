"""Matched calibration, threshold and later-parent bootstrap. Fitted classifiers stay fixed."""
from core103 import *
from cal103 import applycal,fitcal,thresholds,decide,roles,raw_data
from score import groups
from concurrent.futures import ProcessPoolExecutor
def one(fam):
    checkseal()
    h,x,y,tr,te,f=roster()
    arrays=raw_data((fam,"preserve","blind"),h,tr,te)
    c,t=roles(f[tr],-1)
    y0=y[tr]
    q=h.Q_D.values
    h,y=B.join_labels(h,y,te)
    g=groups(h,y,te)
    truth=y[te]
    rng=np.random.default_rng(103600)
    out=[]
    for rep in range(200):
        ca=B.resample(rng,y0,np.flatnonzero(c))
        th=B.resample(rng,y0,np.flatnonzero(t))
        assert not np.intersect1d(ca,th).size
        test={k:B.resample(rng,truth,np.flatnonzero(g[k])) for k in ["usable","extra","matched"]}
        for i,method,rule in [(0,"temperature","shared"),(1,"partial","guarded")]:
            p=arrays["oof"][i]
            pars=fitcal(p[ca],y0[ca],q[tr[ca]],method)
            thp=applycal(p[th],q[tr[th]],method,pars)
            limits=thresholds(thp,y0[th],q[tr[th]])[rule]
            for group,j in test.items():
                qq=q[te[j]]
                prob=applycal(arrays["later"][i,j],qq,method,pars)
                d=decide(prob,qq,limits)
                m=B.assess(truth[j],prob,d)
                out.append(dict(family=fam,rep=rep,group=group,arm=["control","challenger"][i],
                           sparse=limits[0],well=limits[1],**m))
    return out
def main():
    with ProcessPoolExecutor(2) as ex:
        df=pd.DataFrame([r for chunk in ex.map(one,D["families"]) for r in chunk])
    df.to_csv(R/"role_draws.csv",index=False)
    rows=[]
    for (fam,g),a in df.groupby(["family","group"]):
        v=a.set_index(["arm","rep"]).sort_index()
        for field in ["AP","low","recall","FPR","loss","TP","FP","brier"]:
            delta=v.loc["challenger",field]-v.loc["control",field]
            assert len(delta)==200 and delta.notna().all()
            rows.append(dict(family=fam,group=g,metric=field,median=delta.median(),lower=delta.quantile(.025),
                         upper=delta.quantile(.975),fraction_up=(delta>0).mean()))
    pd.DataFrame(rows).to_csv(R/"role_intervals.csv",index=False)
    print(pd.DataFrame(rows).query("group=='usable' and metric in ('AP','recall')").to_string(index=False))
if __name__=="__main__":main()
