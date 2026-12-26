"""Stage-local paths. Original and preserved coverage weights are computed inside each fit."""
import sys,json,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/"v103"
sys.path.insert(0,str(PRE))
import core103 as V
from core103 import B,C,matrix,roster,split_weights,SEED
from cal103 import roles,raw_data,key as old_key
from probes import model
from itertools import combinations
D=json.loads((HERE/"design.json").read_text())
R=HERE/"results"
M=R/"models"
RAW=R/"raw"
EX=[()]+[(k,) for k in range(5)]+list(combinations(range(5),2))
STAGES=["cc","within","direct"]
FAMILIES=D["families"]
def tasks():
    return [(fam,pop,view) for pop,vs in D["views"].items() for view in vs for fam in FAMILIES]
def tag(item):return "_".join(item)
def policy(fam,arch="soft",cal="stage",pop="preserve",view="blind"):
    return "__".join([fam,pop,view,arch,cal])
def ctrl(fam,view="blind",pop="preserve"):return policy(fam,"flat","temp",pop,view)
def cols(view):return V.D["features"][view]
def fitted(item,stage):return M/(tag(item)+"_"+stage+".joblib")
def sealed():
    m=json.loads((R/"seal.json").read_text())["sha256"]
    for k,d in m.items():
        if B.sha(HERE.parent/k)!=d:raise ValueError("Changed locked file "+k)
    return len(m)
def trainstage(fam,stage,a,y,t,w,seed):
    use=(y[t]!=0) if stage=="within" else np.ones(len(t),bool)
    sub=t[use]
    truth=y[sub] if stage=="flat" else ((y[sub]!=0) if stage=="cc" else (y[sub]==2)).astype(int)
    weight=w[use]/w[use].mean()
    assert len(np.unique(truth))==(3 if stage=="flat" else 2)
    m=model(fam,seed)
    kw={"sample_weight" if fam=="lgb" else "extratreesclassifier__sample_weight":weight}
    m.fit(a[sub],truth,**kw)
    return m,sub
def combine_source(old,new):
    return np.column_stack([old,new])
def inputs(item,h,tr,te):
    old=raw_data(item,h,tr,te)
    with np.load(RAW/(tag(item)+".npz"),allow_pickle=False) as a:
        assert np.array_equal(a["ids"],h.index[np.r_[tr,te]])
        return {k:np.concatenate([old[k][:,0] if k=="inner" else old[k][0],a[k]],axis=-1) for k in ["inner","oof","later"]}
