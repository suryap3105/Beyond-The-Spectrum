"""Read-only inference from the pinned baseline. Do not train at enrollment."""
from common8 import *
from predict7 import raw_inputs,design,predictors,apply,logit
import joblib

def frozen(a,h):
    assert a.index.equals(h.index) and list(h.columns)==list(range(5))
    assert h.isna().all(axis=1).eq(h.isna().any(axis=1)).all() and np.all(h.isna()|((h>=0)&(h<=1)))
    b=BASE/"models/balanced_B"
    params={(r["rotation"],r["seed"]):r for r in load(b/"B_fits.json")}
    heads={(r["rotation"],m):r for m in "CD" for r in load(BASE/"models"/MODELS[m]/"models.json") if r["block"]==4}
    aux=np.c_[np.log1p(a.n),np.log1p(a.span),np.log1p(a.snr.clip(lower=0)),a.color.fillna(0),a.color.isna(),
              a.err.fillna(.6),a.peak_sd.fillna(20),a.pairs.fillna(0),a.r_fade.fillna(0),a.r_dm15.isna()]
    aux=np.nan_to_num(aux,nan=0,posinf=30,neginf=-30)
    ok=(a.sn3.ge(2)&a.nights.ge(2)&h.notna().all(axis=1)).values
    H=logit(h.clip(.0001,.9999)).fillna(-12).to_numpy()
    delta=np.zeros_like(H)
    for seed in range(661020,661040):
        f=joblib.load(b/f"forest_{seed}.joblib")
        assert f["seed"]==seed
        u=a[f["fields"]].to_numpy(float,copy=True)
        u[~np.isfinite(u)]=np.nan
        p=f["forest"].predict_proba(f["imputer"].transform(u))
        cc=1-p[:,0]
        v=design(cc,(p[:,2]/np.maximum(1.e-9,cc)).clip(0,1),aux)
        for k in range(5):
            m=params[k,seed]
            Z=np.c_[((v-m["mu"])/m["sd"]).clip(-4,4),np.ones(len(a))]
            delta[:,k]+=(Z@m["coef"]).clip(-3,3)*ok*.5/20
    rotations=[]
    for k in range(5):
        bscore=H[:,k]+delta[:,k]
        x=predictors(a,H[:,k],bscore)
        rotations.append(np.c_[H[:,k],bscore,apply(x,ok,heads[k,"C"]),apply(x,ok,heads[k,"D"])])
    raw=np.stack(rotations,axis=1)
    assert np.isfinite(raw).all()
    one=[int(hashlib.sha256(("n6-review/"+o).encode()).hexdigest(),16)%5 for o in a.index]
    return tuple(pd.DataFrame(z,index=a.index,columns=list("ABCD")) for z in (raw.mean(1),raw[np.arange(len(a)),one]))

def predict(m,curves):
    # Only the observer inputs reach the archived photometry and H functions.
    return frozen(*raw_inputs(m[["ebv","trigger"]],curves))

def replay():
    baseline_check()
    from history5 import raw
    from lib4 import cohort
    hist,old=raw()
    later,recent=cohort()
    m=pd.concat([old[["ebv","trigger"]],later[["ebv","trigger"]]])
    tables=predict(m,{**hist,**recent})
    records=[]
    for i,z in enumerate(tables):
        ref=scores(bool(i)).loc[z.index]
        for arm in "ABCD":
            error=(z[arm]-ref[arm]).abs().max()
            changed=sum(int(((z[arm]>v)!=(ref[arm]>v)).sum()) for v in cuts()[arm].values())
            assert changed==0 and error<1e-6
            records.append(dict(aggregation=["five","single"][i],model=arm,n=len(m),max_error=error,changed_calls=changed))
    csv(OUT/"raw_replay.csv",records)
    print("Full raw baseline replay",len(m),"parents, 0 changed decisions")
if __name__=="__main__":replay()
