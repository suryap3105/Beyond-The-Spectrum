"""Train matched probes, without loading later outcomes. Save every OOF score."""
from common102 import *
from concurrent.futures import ProcessPoolExecutor
from probes import fit
import warnings
warnings.filterwarnings("ignore",message="X does not have valid feature names")

def init():
    global h,x,y,te,tr,ref,f,w,grid
    h,x,y,te=data()
    tr,ref,f,w=split(h,y,te)
    grid=arms(x)

def one(pair):
    kind,arm=pair
    key=kind+"__"+arm
    a=matrix(x,grid[arm])
    scores=np.full((len(h),3),np.nan)
    for j in range(5):
        t=tr[f[tr]!=j]
        v=tr[f[tr]==j]
        rr=ref[f[ref]!=j]
        m=fit(a,y,t,rr,kind,B.SEED+j,w)
        scores[v]=m.predict_proba(a[v])
    ca=tr[f[tr]<2]
    th=tr[f[tr]>=2]
    temp=B.temperature(y[ca],scores[ca])
    cut=B.cutoff(y[th],B.calibrated(scores[th],temp)[:,2])
    est=fit(a,y,tr,ref,kind,B.SEED+5,w)
    use=te[h.ok_gr.to_numpy()[te]]
    scores[use]=est.predict_proba(a[use])
    p=np.full_like(scores,np.nan)
    p[use]=B.calibrated(scores[use],temp)
    d=B.decisions(p[te],cut)
    assert np.isfinite(scores[tr]).all() and np.array_equal(d>=0,h.ok_gr.values[te])
    if arm in ("base","full"):
        joblib.dump(dict(estimator=est,temp=temp,cut=cut,cols=grid[arm]),MODEL/(key+".joblib"),compress=3)
    print(key,"columns",a.shape[1],flush=True)
    return (key,dict(key=key,columns=a.shape[1],cols=grid[arm],temp=temp,cut=cut),
            scores[tr],scores[te],p[te],d)

def main():
    MODEL.mkdir(exist_ok=True,parents=True)
    init()
    order=["base","full"]+[k for k in grid if k not in ("base","full")]
    tasks=[(fam,k) for k in order for fam in D["families"]]
    info=[]
    pred={}
    control=pd.read_csv(B.R/"sensitivity_forecast.csv.gz",float_precision="round_trip")
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for key,row,oof,raw,p,d in pool.map(one,tasks):
            if key.endswith("__base"):
                c=control[control.key.eq(key.split("__")[0]+"__preserve_cells")]
                assert np.array_equal(c.object_id,h.index[te])
                assert np.array_equal(c.decision,d)
                assert np.allclose(c[B.CL],p,atol=1.e-12,rtol=0,equal_nan=True)
                print("Confirmed",key,"matches V10.1",flush=True)
            info.append(row)
            for name,val in zip(["oof","raw","prob","decision"],[oof,raw,p,d]):
                pred[key+"__"+name]=val
    np.savez_compressed(R/"predictions.npz",**pred,train=h.index[tr].to_numpy(str),later=h.index[te].to_numpy(str))
    pd.DataFrame(info).to_csv(R/"arms.csv",index=False)

if __name__=="__main__":main()
