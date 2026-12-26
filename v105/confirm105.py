"""Reuse matched full-history scores from frozen controls and fit missing binary experts.
The later roster is unlabelled here. These forecasts are used only after the historical decision.
"""
from base105 import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
def model_file(fi,pi,branch,stage):
    fam=D["families"][fi];pop=D["populations"][pi]
    if branch==0 and pop=="original":branch=-1
    if stage=="flat":
        return V.model_path(fam,pop,"blind",{-1:"pool",0:"sparse",1:"well"}[branch])
    if branch==-1 and pop!="expanded":return A.fitted((fam,pop,"blind"),stage)
    return DEV/f"{fi}_{pi}_{branch}_{stage}.joblib"
def fill(pair):
    fi,pi=pair
    fam=D["families"][fi];pop=D["populations"][pi]
    h,x,y,tr,te,f,side=layout()
    valid=h.ok_gr.values[te]
    ix=np.r_[tr,te[valid]]
    assert (y[te]==-1).all()
    item=(fam,pop,"blind")
    q=h.Q_D.values
    a=features(x,130)
    old=A.raw_data(item,h,tr,te)
    preds=np.full((2,len(ix),6),np.nan)
    preds[:,:,:3]=np.concatenate([old["oof"],old["later"][:,valid]],axis=1)
    if pop!="expanded":
        raw=A.inputs(item,h,tr,te)
        preds[0]=np.concatenate([raw["oof"],raw["later"][valid]])
    rows=[]
    for outer in range(-1,5):
        target=np.flatnonzero(f[ix]==outer)
        t,w=split_weights(y,tr[f[tr]!=outer],h.original.values,q,pop)
        assert not np.intersect1d(t,ix[target]).size
        seed=A.SEED+(5 if outer<0 else outer)
        for branch in [-1,0,1]:
            ids=q[t]==branch if branch>=0 else np.ones(len(t),bool)
            v=target[q[ix[target]]==branch] if branch>=0 else target
            count=np.bincount(y[t[ids]],minlength=3)
            borrowed=branch>=0 and min(count)<25
            if borrowed:
                assert pop=="original" and branch==0
                preds[1,v]=preds[0,v]
                fitted=0
            elif pop!="expanded" and branch<0:
                fitted=0
            else:
                for k,stage in enumerate(STAGES[1:]):
                    m,sub=A.trainstage(fam,stage,a,y,t[ids],w[ids],seed)
                    preds[int(branch>=0),v,k+3]=m.predict_proba(a[ix[v]])[:,1]
                    if outer==-1:
                        file=model_file(fi,pi,branch,stage)
                        assert file.parent==DEV
                        joblib.dump(m,file,compress=2)
                fitted=3
            rows.append(dict(family=fam,population=pop,fold=outer,branch=branch,training=len(t[ids]),Ibc=count[2],targets=len(v),
                       borrowed=borrowed,new_fits=fitted,seed=seed,reused=0 if borrowed else 4-fitted))
    assert np.isfinite(preds).all()
    np.savez_compressed(DEV/f"confirmed_{fi}_{pi}.npz",ids=h.index[ix].to_numpy(str),scores=preds)
    print("Full-history bank",fam,pop,flush=True)
    return rows
def main():
    locked(R/"plan.json")
    with ProcessPoolExecutor(2) as pool:
        tab=[r for part in pool.map(fill,product(range(2),range(3))) for r in part]
    summary=pd.DataFrame(tab)
    summary.to_csv(DEV/"confirmation_fits.csv",index=False)
    print("New full-history fits",summary.new_fits.sum(),flush=True)
def full_data(h,tr,te):
    valid=h.ok_gr.values[te]
    ix=np.r_[tr,te[valid]]
    a=np.empty((2,3,2,len(ix),6))
    for fi,pi in product(range(2),range(3)):
        with np.load(DEV/f"confirmed_{fi}_{pi}.npz",allow_pickle=False) as saved:
            assert np.array_equal(saved["ids"],h.index[ix])
            a[fi,pi]=saved["scores"]
    return a
if __name__=="__main__":main()
