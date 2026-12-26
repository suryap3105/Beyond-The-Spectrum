"""Paired resampled training, out-of-bag history and later parents. Ranking only."""
from common102 import *
from probes import fit
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings("ignore",message="X does not have valid feature names")
def seal():
    paths=[HERE/f for f in ["common102.py","physical.py","study102.py","predict102.py","design.json","refits102.py"]]
    paths+=[B.HERE/"reproduction.json",B.HERE/"sources.json",B.V/"reproduction.json"]
    paths+=[R/f for f in ["features.json","physical.npz","split.csv","arms.csv","predictions.npz","stress.npz","replay.csv"]]
    paths+=list(MODEL.glob("*.joblib"))
    assert all(p.exists() for p in paths) and len(list(MODEL.glob("*.joblib")))==4
    lock(R/"seal.json",paths)
    print("Sealed",verify(R/"seal.json"),"inputs and forecasts",flush=True)

def init():
    global X,TR,REF,Y,W,BINS,OLD,VALID
    h,x,y,te=data()
    TR,REF,_,W=split(h,y,te)
    X=[matrix(x,"gr+z"),matrix(x,"gr+z+"+"+".join(BLOCKS))]
    OLD=h.prior_support.to_numpy()
    BINS=[TR[(y[TR]==i)&(OLD[TR]==j)] for i in range(3) for j in (0,1)]
    _,Y=B.join_labels(h,y,te)
    VALID=te[h.ok_gr.values[te]&(Y[te]>=0)]
def draw(k):
    rng=np.random.default_rng(B.SEED+102000+k)
    t=np.sort(np.concatenate([rng.choice(j,len(j)) for j in BINS]))
    oob=np.setdiff1d(TR,t)
    idx={}
    for split_name,a in [("history_oob",oob),("later",VALID)]:
        for name,j in [("usable",a),("matched",a[OLD[a]]),("extra",a[~OLD[a]])]:
            idx[split_name,name]=B.resample(rng,Y,j)
    out=[]
    for fam in D["families"]:
        scores=[]
        for a in X:
            m=fit(a,Y,t,REF,fam,B.SEED+7000+k,W)
            p=np.full(len(Y),np.nan)
            j=np.r_[oob,VALID]
            p[j]=m.predict_proba(a[j])[:,2]
            scores.append(p)
        for (cohort,name),j in idx.items():
            v0,v1=[np.array(B.curve(Y[j],s[j])) for s in scores]
            out.append(dict(draw=k,family=fam,cohort=cohort,group=name,parents=len(j),Ibc=sum(Y[j]==2),
                    AP_base=v0[0],AP_full=v1[0],AP=v1[0]-v0[0],partial=v1[1]-v0[1],low=v1[2]-v0[2]))
    return out
def main():
    verify(R/"seal.json")
    stamp=B.sha(R/"seal.json")
    resume=R/"refit_partial.csv"
    done=[]
    if resume.exists():
        prev=pd.read_csv(resume,float_precision="round_trip")
        if prev.stamp.eq(stamp).all() and (prev.groupby("draw").size()==12).all():
            done=prev.to_dict("records")
    with ProcessPoolExecutor(5,initializer=init) as ex:
        start=len(done)//12
        for k,rows in enumerate(ex.map(draw,range(start,100)),start+1):
            done.extend(rows)
            if k%10==0:
                pd.DataFrame(done).assign(stamp=stamp).to_csv(resume,index=False)
                print(k,"of 100 paired training samples",flush=True)
    df=pd.DataFrame(done).assign(stamp=stamp)
    assert len(df)==1200 and df.draw.nunique()==100
    resume.replace(R/"refits.csv")
    rows=[]
    for key,v in df.groupby(["family","cohort","group"]):
        for metric in ("AP","low","partial"):
            s=v[metric]
            rows.append(dict(family=key[0],cohort=key[1],group=key[2],metric=metric,draws=len(s),
                 mean=s.mean(),median=s.median(),lower=s.quantile(.025),upper=s.quantile(.975),fraction_up=(s>0).mean()))
    pd.DataFrame(rows).to_csv(R/"refit_summary.csv",index=False)
if __name__=="__main__":
    if "--seal" in sys.argv:seal()
    main()
