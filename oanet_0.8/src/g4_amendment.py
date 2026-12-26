"""G4 amendment v2. No model training or study score access."""
from common import *
import pandas as pd
import numpy as np
from protocol import check,weights,summarize
import hashlib

FOLD1=2019
POOL=(2020,2021,2022,2023)
ORDER=("fixed_phase","dropout","two_stage","host")
BASE="ceac6421cfc527076f7442827e779f32741019dc50453b22feedae0bef84d21b"
DOC=ROOT/"preregistration/PREREG_0.8_G4_v2.md"

def pool_predictions(frame):
    if frame.parent.isna().any() or frame.parent.duplicated().any() or not frame.fold.isin([FOLD1,*POOL]).all():
        raise ValueError("Invalid out-of-fold identities or years")
    if set(frame.fold)!=set((FOLD1,*POOL)):raise ValueError("Report each validation year")
    return frame.loc[frame.fold.isin(POOL)].sort_values("parent"),frame.loc[frame.fold.eq(FOLD1)].sort_values("parent")

def ranking_decision(previous,attempt,stats):
    if tuple(previous)!=ORDER[:len(previous)] or len(previous)>=len(ORDER) or attempt!=ORDER[len(previous)]:
        raise ValueError("Unregistered or out-of-order change")
    if attempt=="host":return "skip_no_time_safe_join"
    return "keep" if stats["supported"] and stats["low"]>0 else "reject"

def calibration_losses(y,p,w):
    # Fixed-bin reliability error. Aggregate the weighted residual in each bin.
    codes=np.minimum(np.floor(10*p).astype(int),9)
    err=p-y
    ece=sum(np.abs(w[:,codes==j]@err[codes==j]) for j in range(10))
    return {"Brier":(w@(err**2))/w.sum(axis=1),"ECE":ece/w.sum(axis=1)}

def calibration_decision(frame):
    # Input is already restricted to the common, prespecified validation pool.
    cols={"parent","y","raw","platt"}
    if set(frame)!=cols or frame.parent.duplicated().any() or frame.parent.isna().any():
        raise ValueError("Require matched, complete parent predictions only")
    f=frame.sort_values("parent")
    y,p=check(f.y,f.raw)
    _,c=check(f.y,f.platt)
    values={k:[] for k in ("Brier","ECE")}
    for w in weights(len(f)):
        a=calibration_losses(y,p,w)
        b=calibration_losses(y,c,w)
        for k in values:values[k].append(b[k]-a[k])
    d={k:summarize(np.concatenate(v)) for k,v in values.items()}
    keep=(all(v["supported"] for v in d.values()) and d["Brier"]["high"]<0 and d["ECE"]["value"]<=0)
    return bool(keep),d

def build():
    original=ROOT/"preregistration/PREREG_0.8.md"
    if hashlib.sha256(original.read_bytes()).hexdigest()!=BASE:raise ValueError("Original changed")
    a=pd.read_csv(OUT/"rolling_audit.csv")
    if list(a.validate)!=[FOLD1,*POOL]:raise ValueError("Unexpected validation years")
    cols=["validation","Ibc","HB_clear","HB_clear_Ibc"]
    v=a.loc[a.validate.isin(POOL),cols].sum()
    counts=pd.DataFrame([dict(scope="separate first fold",**a.iloc[0][cols].to_dict()),
                         dict(scope="primary 2020-23",**v.to_dict()),
                         dict(scope="descriptive all years",**a[cols].sum().to_dict())])
    save(counts,"amended_population.csv")
    params=dict(years=POOL,diagnostic_only=FOLD1,order=ORDER,host="disabled_no_time_safe_join",calibration="paired_Brier_upper95_lt_zero_and_ECE_point_nonincrease",seed=SEED,draws=REP)
    write("configs/G4_v2.json",json.dumps(params,indent=2))
    template=Path("preregistration/G4_v2.template.md").read_text(encoding="utf8")
    body=template.replace("{{COUNTS}}",md(counts)).replace("{{ORIGINAL}}",BASE)
    for name in ("src/g4_amendment.py","configs/G4_v2.json"):
        body=body.replace("{{"+name+"}}",hashlib.sha256(Path(name).read_bytes()).hexdigest())
    if DOC.exists() and DOC.read_text(encoding="utf8").strip()!=body.strip():
        raise ValueError("Version already exists. Write a new dated amendment.")
    write(DOC,body)
    digest=hashlib.sha256(DOC.read_bytes()).hexdigest()
    write(DOC.with_suffix(".sha256"),digest+"  "+DOC.name)
    print(counts.to_string(index=False),digest,sep="\n")

if __name__=="__main__":
    with run(4,"G4-v2","preregistration/G4_v2.template.md"):
        build()
