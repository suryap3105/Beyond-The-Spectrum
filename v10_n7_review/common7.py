"""Immutable paths, metrics and stage seals for the N7 study."""
import json, os, sys, hashlib
from pathlib import Path
if not __debug__: raise RuntimeError("Assertions required")
sys.dont_write_bytecode = True
if hasattr(sys.stdout,"reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
for k in ["MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="1"
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import beta,rankdata
from sklearn.metrics import average_precision_score,roc_auc_score

W=Path(__file__).resolve().parent
R=W.parent
O=Path(os.environ.get("N7_OUTPUT",W/"results")).resolve()
assert O==W/"results" or O.parent==W/"replays"
B=R/"v10_n6_review/runs/2086c4d6835645e78ff9c12e5cdc126b"
V=R/"v10_n5/results"
T=R/"v10_n4/results"
Q=R/"v10_nppp/results"
S=R/"v101_102c/sources/catalogues"
CAP={"strict":(10,824),"binding":(32,1410),"secondary":(56,1410)}
def num(n,b):
    i,j=CAP[b]
    return int(n)*i//j
def read(p):
    return pd.read_csv(p,low_memory=False,dtype={"host_id":str,"galaxy":str},float_precision="round_trip").set_index("oid",verify_integrity=True)
def save(x,name):
    if not isinstance(x,pd.DataFrame): x=pd.DataFrame(x)
    x.to_csv(O/name,mode="x",index=False,float_format="%.17g",
             compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)
def note(s,name):
    with (O/name).open("x",encoding="utf8") as f:f.write(s.strip()+"\n")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def seal(name,paths):
    d={p.relative_to(R).as_posix():sha(p) for p in sorted(set(paths))}
    note(json.dumps(d,indent=2),name+".json")
    print(name,len(d),flush=True)
def check(p):
    obj=json.loads(p.read_text())
    for key,val in obj.get("files",obj).items():assert sha(R/key)==val,key
def freeze():
    O.mkdir(parents=True,exist_ok=False)
    records=[B/"record.json",R/"v10_n6/record.json",R/"v10_n6/results/baseline.json",B/"fit_protocol.json",B/"prescore.json"]
    for p in records:check(p)
    files=[*records,W/"protocol.md",W/"common7.py",R/"v101_102j/frozen.npz",R/"v101_102j/experts.npz",
           R/"v10_n/results/observed.joblib",R/"v10_n/results/bank.npz",R/"v10_n/physical.py",
           R/"v10_nplus/results/ledger.csv",R/"v10_nplus/results/host_context.csv",R/"v101s/results/joint_parents.csv",
           R/"v10/inputs/identity_records.csv.gz",Q/"panel.csv",Q/"sensitivity/panel.csv",T/"outcomes.csv",T/"H_external.csv.gz",
           T/"trajectories.csv.gz",T/"historical_features.csv.gz",*S.glob("SN20??.gz")]
    files.extend(V/n for n in ["H_oof.csv","historical_H.csv.gz","roles.csv","yse.csv","yse_phot.csv.gz","yse_template_scores.csv","response_scores.csv"])
    files.extend(B/n for n in ["partitions.csv","calibrated.csv.gz","cutoffs.csv","static_inputs.csv.gz","residual_inputs.csv.gz",
                              "training.csv","scores.csv.gz","single_rotation_scores.csv.gz","external_rotations.csv","sample_indices.csv.gz"])
    files.extend([V/"band_intervals.csv",V/"response_ablation.csv",R/"v10_n/protocol.json",
                  R/"v10/README.md",R/"v10_n4/plan.md",R/"v10_n6_review/features.py",R/"v10_n6_review/refit.py"])
    files.extend(R/path for path in ["v10_n6/tail6.py","v10_n6/core6.py","v10_n5/base5.py",
            "v10_n5/observability5.py","v10_n4/lib4.py","v10_n/cohorts.py","v10_m/sample.py","v10_m/light.py"])
    seal("freeze",files)
def threshold(negative,b):
    assert len(negative) and np.isfinite(negative).all()
    return np.sort(negative)[::-1][num(len(negative),b)]
def ranked(scores,y,b):
    return scores>threshold(scores[~y],b)
def ppv(recall,fpr):
    return .083*recall/(.083*recall+.917*fpr) if recall+fpr else np.nan
def summary(y,call,h):
    tp,fp=int(sum(y&call)),int(sum(~y&call))
    n,m=int(y.sum()),int((~y).sum())
    return dict(positive=n,negative=m,TP=tp,FP=fp,gain=sum(y&call&~h),lost=sum(y&~call&h),
                fp_added=sum(~y&call&~h),fp_removed=sum(~y&~call&h),recall=tp/n,FPR=fp/m,
                precision083=ppv(tp/n,fp/m),upper95=beta.ppf(.95,fp+1,m-fp) if fp<m else 1.)
def populations():
    p=read(B/"partitions.csv")
    r=read(V/"roles.csv")
    dev=r.loc[p.index[p.role.eq("crossfit")]].copy()
    dist=read(Q/"panel.csv")
    extra=read(Q/"sensitivity/panel.csv")
    later=read(T/"outcomes.csv")
    cut=r.loc[p.index[p.role.eq("cut")]]
    assert len(dev)==869 and dev.parent.is_unique and not dev.shared_host.any() and not dev.close.any()
    assert p.index.is_unique and p.loc[p.role.ne("external"),"parent"].is_unique
    assert dev.fold.equals(p.loc[dev.index,"fold"].astype(dev.fold.dtype))
    assert not set(p.loc[p.role.ne("external"),"parent"]) & (set(extra.parent)|set(later.parent))
    assert extra.parent.is_unique and later.parent.is_unique and not set(extra.parent)&set(later.parent)
    assert dist.truth.equals(extra.loc[dist.index,"truth"])
    assert len(cut)==307 and sum(cut.truth.ne("Ibc"))==295
    return p,cut.index[cut.truth.ne("Ibc")],dict(development=dev,chronological=dist,enriched=extra,
                 later_known=later[later.truth.isin(["Ia","Ibc","II"])])
def features():
    q=pd.read_csv(T/"trajectories.csv.gz").query("arm=='full'").set_index("oid")
    t=pd.concat([q,read(T/"historical_features.csv.gz")])
    x=read(B/"static_inputs.csv.gz")
    a=t.loc[x.index].copy()
    a[x.columns]=x
    return a
def means():
    return read(B/"calibrated.csv.gz")[["H","half_balanced"]].rename(columns={"H":"A","half_balanced":"B"})
if __name__=="__main__":freeze()
