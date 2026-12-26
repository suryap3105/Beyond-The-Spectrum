"""V10.3 stage-local data boundary. Reuse immutable earlier measurements."""
import sys,json,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/"v102"
sys.path.insert(0,str(PRE))
import common102 as C
from common102 import B, matrix
D=json.loads((HERE/"design.json").read_text())
R=HERE/"results"
M=R/"models"
RAW=R/"raw"
SEED=B.SEED
warnings.filterwarnings("ignore",message="X does not have valid feature names")
def checkseal():
    manifest=json.loads((R/"seal.json").read_text())["sha256"]
    for k,d in manifest.items():
        if B.sha(HERE.parent/k)!=d:raise ValueError("Sealed file changed "+k)
    return len(manifest)
def tasks():
    return [(fam,pop,view) for fam in D["families"] for pop,views in D["populations"].items() for view in views]
def roster():
    h,x,y,te=C.data()
    tr,ref,f,_=C.split(h,y,te)
    assert not set(h.parent.iloc[tr])&set(h.parent.iloc[te])
    assert not (h.iloc[tr].v97|h.iloc[tr].disputed).any()
    x["mask"]=np.isfinite(matrix(x,"+".join(C.BLOCKS))).astype("f4")
    return h,x,y,tr,te,f
def qd(d):
    for b in (0,1):
        a=d[d[:,1]==b]
        flux,e=abs(a[:,2]),a[:,3]
        if not (sum(flux/e>3)>=5 and np.std(flux)>=e.mean() and np.ptp(flux)>=3*e.mean()):return False
    return True
def audit():
    R.mkdir(exist_ok=True)
    h,x,y,tr,te,f=roster()
    v=C.curves(h)
    test=np.array([qd(v[i][0]) for i in h.index])
    assert np.array_equal(test,h.Q_D)
    j=np.r_[tr,te]
    a=h.iloc[j].copy()
    assert np.all(f[te]==-1) and (a.parent.is_unique)
    ledger=a[["parent","sample","original","new_dated","ok_gr","ok_force","Q_D","available_mjd","has_host","prior_support","n","n_g","n_r"]].copy()
    ledger["fold"]=f[j]
    ledger["latest_detection"]=[max(v[i][0][:,0],default=np.nan) for i in a.index]
    ledger["z_recorded"]=a.redshift.gt(0)
    ledger["z_available_mjd"]=np.nan
    ledger["host_available_mjd"]=np.nan
    ledger["metadata_reason"]="no independent timestamp"
    ledger["primary_route"]=np.select([~a.ok_gr&a.ok_force,~a.ok_gr,a.Q_D],["abstain_forced_only","abstain_insufficient","blind_well"],default="blind_sparse")
    ledger["archive_route"]=np.where(a.ok_gr&a.redshift.gt(0),np.where(a.Q_D,"recorded_well","recorded_sparse"),ledger.primary_route)
    ledger["force_used"]=False
    assert (ledger.loc[h.index[tr],"latest_detection"]<=B.DATE).all()
    ledger.to_csv(R/"routes.csv")
    log=[]
    for k in range(-1,5):
        other=[z for z in range(5) if z!=k]
        for a1 in other:
            log.append(dict(outer=k,score_fold=a1,role="calibration" if a1 in other[:2] else "threshold",
                       training_folds=" ".join(str(b) for b in other if b!=a1),
                       rows=sum(f[tr]==a1),Ibc=sum((f[tr]==a1)&(y[tr]==2))))
    pd.DataFrame(log).to_csv(R/"roles.csv",index=False)
    print(ledger.groupby(["fold","primary_route"]).size().to_string(),flush=True)
def split_weights(y,t,original,q,pop):
    ref=t[original[t]]
    if pop=="original":t=ref
    w=np.ones(len(t))
    if pop=="preserve":
        for b in (0,1):
            for label in range(3):
                use=(q[t]==b)&(y[t]==label)
                assert use.any()
                w[use]=sum((q[ref]==b)&(y[ref]==label))/sum(use)
    target=np.sqrt(np.bincount(y[ref],minlength=3))
    w*= (target/np.bincount(y[t],weights=w,minlength=3))[y[t]]
    assert np.allclose(np.bincount(y[t],weights=w,minlength=3),target)
    return t,w/w.mean()
def model_path(fam,pop,view,branch):
    return M/("_".join([fam,pop,view,branch])+".joblib")
def starter():
    return ["_".join(s) for s in tasks()]
def sname(fam,pop,view):return "_".join([fam,pop,view])
if __name__=="__main__":audit()
