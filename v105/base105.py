"""Shared study geometry. No later outcomes in development."""
import sys,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from itertools import product,combinations
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/"v104"
sys.path.insert(0,str(PRE))
import base104 as A
from base104 import V,C,B,roster,model,split_weights,matrix
from prospective import GATES,MINIMUM,OPEN
D=json.loads((HERE/"design.json").read_text())
R=HERE/"results";CACHE=R/"banks";DEV=R/"development";F=R/"factorial"
MASKS=list(range(131))
SPECIAL={128:"availability",129:"scatter",130:"blind"}
STAGES=["flat","cc","within","direct"]
LEVELS=["families","populations","routes","architectures","calibration","sources","cutoffs","retention"]
COLUMNS=["family","population","route","arch","cal","source","cut","retain"]
POL=list(product(*[range(len(D[k])) for k in LEVELS]))
assert len(POL)==1728 and D["groups"]==C.BLOCKS
def labels(i):return [D[k][j] for k,j in zip(LEVELS,POL[i])]
def code(i):return "__".join(labels(i))
def reference(fam):return POL.index((fam,2,0,0,1,0,0,0))
def desc(mask):return SPECIAL[mask] if mask in SPECIAL else "+".join([k for j,k in enumerate(D["groups"]) if mask&(1<<j)]) or "base"
def features(x,mask):
    if mask==130:return matrix(x,"gr")
    if mask<128:return matrix(x,"+".join(["gr","z"]+[k for j,k in enumerate(D["groups"]) if mask&(1<<j)]))
    assert mask in (128,129)
    return matrix(x,"gr+z+"+("mask" if mask==128 else "scatter"))
def layout():
    h,x,y,tr,te,f=roster()
    C.arms(x)
    assert np.all(y[te]<0) and h.parent.iloc[tr].is_unique
    assert not set(h.parent.iloc[te])&set(h.parent.iloc[tr])
    orig=h.original.values; q=h.Q_D.values
    # Partition inside each archive fold, preserving source, class and coverage counts.
    side=np.full(len(y),-1,int)
    rng=np.random.default_rng(D["seed"])
    for j,c,o,b in product(range(5),range(3),range(2),range(2)):
        t=tr[(f[tr]==j)&(y[tr]==c)&(orig[tr]==o)&(q[tr]==b)]
        t=rng.permutation(t)
        side[t]=(np.arange(len(t))+j+c+o+b)%2
    assert (side[tr]>=0).all()
    return h,x,y,tr,te,f,side
def folders():
    for path in [R,CACHE,DEV,F]:path.mkdir(exist_ok=True,parents=True)
def locked(file):
    data=json.loads(file.read_text())["sha256"]
    for k,d in data.items():
        if B.sha(HERE.parent/k)!=d:raise ValueError("Changed locked file "+k)
    return len(data)
def lock(file,paths):
    if file.exists():raise FileExistsError(file.name)
    assert all(p.is_file() for p in paths)
    file.write_text(json.dumps(dict(sha256={p.relative_to(HERE.parent).as_posix():B.sha(p) for p in sorted(paths)}),indent=1))
def config():
    folders()
    h,x,y,tr,te,f,s=layout()
    ledger=pd.DataFrame([dict(id=i,key=code(i),**dict(zip(COLUMNS,labels(i)))) for i in range(len(POL))])
    ledger.to_csv(R/"policies.csv",index=False)
    masks=[]
    for k in MASKS:
        masks.append(dict(mask=k,groups=desc(k),n_features=features(x,k).shape[1],planned=len(POL),
           requires_z=k!=130,requires_host=(k==128 or (k<128 and bool(k&32))),eligible_at_screen=False,
           status="compact control" if k==130 else "archive only",**{b:int(bool(k&(1<<j))) if k<128 else -1 for j,b in enumerate(C.BLOCKS)}))
    pd.DataFrame(masks).to_csv(R/"masks.csv",index=False)
    pd.DataFrame(dict(id=h.index[tr],parent=h.parent.values[tr],fold=f[tr],calibration_half=s[tr]==0,original=h.original.values[tr],
        well=h.Q_D.values[tr],recorded_z=h.redshift.gt(0).values[tr])).to_csv(R/"roles.csv",index=False)
    lock(R/"plan.json",[PRE/"reproduction.json",HERE/"design.json",HERE/"base105.py",HERE/"train105.py",
                R/"roles.csv",R/"policies.csv",R/"masks.csv"])
    print("Locked design",len(MASKS)*len(POL),"compact policies,",len(POL),"full policies",flush=True)
if __name__=="__main__":config()
