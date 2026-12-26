"""Precompute nested parent-disjoint predictions. No access to later labels."""
from core103 import *
from probes import model
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

def init():
    global H,X,Y,T,L,F,Q,ORIG,USE
    H,X,Y,T,L,F=roster()
    Q=H.Q_D.values
    ORIG=H.original.values
    USE=H.ok_gr.values
def train_one(item):
    fam,pop,view=item
    name=sname(*item)
    a=matrix(X,D["features"][view])
    # One full fit, five outer fits, ten two-fold exclusions reused symmetrically.
    pairs=[()]+[(k,) for k in range(5)]+list(combinations(range(5),2))
    inner=np.full((5,2,len(T),3),np.nan)
    oof=np.full((2,len(T),3),np.nan)
    later=np.full((2,len(L),3),np.nan)
    hist_fold=F[T]
    rows=[]
    for n,held in enumerate(pairs):
        if held:
            where=np.flatnonzero(np.isin(hist_fold,held))
            val=T[where]
        else:
            where=np.flatnonzero(USE[L])
            val=L[where]
        t,w=split_weights(Y,T[~np.isin(hist_fold,held)],ORIG,Q,pop)
        assert np.intersect1d(t,val).size==0 and not np.isin(F[t],held).any()
        scores=np.full((2,len(val),3),np.nan)
        for b,branch in [(-1,"pool"),(0,"sparse"),(1,"well")]:
            j=(Q[t]==b) if b>=0 else np.ones(len(t),bool)
            z=(Q[val]==b) if b>=0 else np.ones(len(val),bool)
            ct=np.bincount(Y[t[j]],minlength=3)
            weights=w[j]/w[j].mean()
            fallback=bool(b>=0 and min(ct)<25)
            seed=SEED+(held[0] if len(held)==1 else n if n else 5)
            rows.append(dict(name=name,exclusion=n,held=" ".join(map(str,held)) or "final",branch=branch,fallback=fallback,
                 n=sum(j),Ia=ct[0],II=ct[1],Ibc=ct[2],effective_n=weights.sum()**2/(weights@weights),seed=seed,
                 targets=sum(z),train_hash=hashlib.sha256("|".join(H.index[t[j]]).encode()).hexdigest()))
            if fallback:
                scores[1,z]=scores[0,z]
                continue
            m=model(fam,seed)
            kw={"sample_weight" if fam=="lgb" else "extratreesclassifier__sample_weight":weights}
            m.fit(a[t[j]],Y[t[j]],**kw)
            if z.any():scores[int(b>=0),z]=m.predict_proba(a[val[z]])
            if not held:
                joblib.dump(m,model_path(fam,pop,view,branch),compress=2)
        assert np.isfinite(scores).all() and np.allclose(scores.sum(2),1)
        if not held:later[:,where]=scores
        elif len(held)==1:oof[:,where]=scores
        else:
            for k in held:
                j=hist_fold[where]!=k
                inner[k][:,where[j]]=scores[:,j]
    assert np.isfinite(oof).all()
    for k,v in enumerate(inner):
        assert np.isnan(v[:,hist_fold==k]).all() and np.isfinite(v[:,hist_fold!=k]).all()
    np.savez_compressed(RAW/(name+".npz"),oof=oof,inner=inner,later=later,train=H.index[T].to_numpy(str),targets=H.index[L].to_numpy(str))
    pd.DataFrame(rows).to_csv(RAW/(name+".csv"),index=False)
    print("Finished",name,flush=True)
    return len(rows)
def main():
    for root in (M,RAW):root.mkdir(exist_ok=True,parents=True)
    pending=[t for t in tasks() if not (RAW/(sname(*t)+".csv")).exists()]
    if pending:
        with ProcessPoolExecutor(6,initializer=init) as ex:
            list(ex.map(train_one,pending))
    tab=pd.concat([pd.read_csv(RAW/(name+".csv")) for name in starter()],ignore_index=True)
    assert len(tab)==len(tasks())*48
    tab.to_csv(R/"fits.csv",index=False)
    print("Classifier fits",sum(~tab.fallback),"pooled fallbacks",sum(tab.fallback),flush=True)
if __name__=="__main__":main()
