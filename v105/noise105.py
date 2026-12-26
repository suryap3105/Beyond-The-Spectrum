"""Secondary perturbation check on full-history blind controls, independent of later target labels."""
from math105 import *
from confirm105 import model_file
from functools import lru_cache
@lru_cache(maxsize=20)
def learner(fi,pi,r,stage):
    return joblib.load(model_file(fi,pi,r,stage))
def main():
    locked(R/"seal.json")
    h,x,y,tr,te,f,s=layout()
    v=te[h.ok_gr.values[te]]
    assert np.all(y[v]<0)
    q=h.Q_D.values[v]
    curves=C.curves(h)
    ds=[curves[k][0] for k in h.index[v]]
    mw=h.MWEBV.values[v]
    params=json.loads((DEV/"parameters.json").read_text())
    with np.load(DEV/"forecasts.npz") as saved:
        masks0=h.ok_gr.values[te]
        dp=saved["d"][:,masks0];pp=saved["p"][:,masks0]
        names=list(saved["keys"])
    groups={}
    for k,name in enumerate(names):
        i=params[name]["policy_id"]
        groups.setdefault(POL[i][:3],[]).append(k)
    rng=np.random.default_rng(104630)
    calls={i:[] for i in range(len(names))}
    rawscore={i:[] for i in range(len(names))}
    with np.load(A.R/"flux.npz") as prior:
        assert np.array_equal(prior["ids"],h.index[v])
        for draw in range(24):
            vals=[]
            for d,ebv in zip(ds,mw):
                z=d.copy();z[:,2]+=rng.normal(size=len(z))*z[:,3]
                vals.append(B.summarize(z,ebv))
            feat=np.stack(vals)
            for (fi,pi,route),keys in groups.items():
                if pi==2 and route==0:
                    raw=prior[D["families"][fi]+str(draw)]
                else:
                    raw=np.full((len(v),6),np.nan)
                    for branch in ([0,1] if route else [-1]):
                        m=q==branch if branch>=0 else np.ones(len(q),bool)
                        r=-1 if pi==0 and branch==0 else branch
                        out=[learner(fi,pi,r,stage).predict_proba(feat[m]) for stage in STAGES]
                        raw[m]=np.column_stack([out[0]]+[a[:,1] for a in out[1:]])
                for k in keys:
                    cfg=params[names[k]]
                    _,_,_,arch,cal,_,_,ret=POL[cfg["policy_id"]]
                    par=np.array(cfg["parameters"])
                    p=predict(raw,arch,cal,par[:2])
                    d=decide(p,q,arch,par[2:],ret)
                    calls[k].append(d);rawscore[k].append(p[:,2])
    rows=[]
    for k,name in enumerate(names):
        for lbl,j in [("usable",np.ones(len(q),bool)),("well",q),("sparse",~q)]:
            pred=np.stack(rawscore[k])[:,j]
            d=np.stack(calls[k])[:,j];ref=dp[k,j]
            rows.append(dict(policy=name,group=lbl,n=j.sum(),draws=len(d),mean_sd=pred.std(0).mean(),
                             p90_sd=np.quantile(pred.std(0),.90),any_decision_change=(d!=ref).mean(),
                             positive_flip=((d==2)!=(ref==2)).mean(),abstain_flip=((d<0)!=(ref<0)).mean()))
    pd.DataFrame(rows).to_csv(R/"flux_stability.csv",index=False)
    print("Conditional flux stresses",len(names),"policies and 24 matched perturbations")
if __name__=="__main__":main()
