"""Shared paths and identity checks. Do not edit or refit the V10 controls."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import pandas as pd
import joblib
HERE=Path(__file__).resolve().parent
V=HERE.parent/"v10"
sys.path.insert(0,str(V))
S=HERE/"sources"
R=HERE/"results"
R.mkdir(exist_ok=True)
from study import state,get_controls,codes,CL
from models import curve,assess,resample,temperature,calibrated,cutoff,decisions,learner
from cohort import aliases,sky,veto,protected,usable,summarize,thin,CONTROL
from v98_features import draws,NAMES
from predict import clip
from v98_curves import detections
SEED=101017
LIMIT=2*np.sin(np.deg2rad(3/3600)/2)
DATE=60675.
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def verify_base():
    m=json.loads((V/"reproduction.json").read_text())["sha256"]
    for k,v in m.items():
        if sha(V.parent/k)!=v: raise ValueError("Changed frozen file "+k)
    for mfile in ("inputs.json","supplement.json"):
        for k,v in json.loads((V/mfile).read_text()).items():
            if sha(V/"inputs"/k)!=v["sha256"]:raise ValueError("Bad original input "+k)
    print("Frozen F0 and V10 hashes checked",flush=True)

def dataset():
    h=pd.read_csv(R/"parents.csv",index_col=0,float_precision="round_trip")
    with np.load(R/"measurements.npz",allow_pickle=False) as data:
        assert np.array_equal(data["ids"],h.index)
        x={k:data[k] for k in data.files if k!="ids"}
    y=h.truth.map(codes).fillna(-1).to_numpy(int)
    te=np.flatnonzero(h["sample"].eq("future"))
    assert (y[te]==-1).all()
    return h,x,y,te

def join_labels(h,y,te):
    t=pd.read_csv(V/"inputs"/"labels.csv",index_col=0).loc[h.index[te]]
    assert np.array_equal(t.parent,h.iloc[te].parent)
    y=y.copy()
    y[te]=t.truth.map(codes).fillna(-1).to_numpy(int)
    h=h.copy()
    h.loc[t.index,"subtype"]=t.type
    return h,y

def metrics(y,p,d):
    met=assess(y,p,d)
    j=d>=0
    if j.any() and (y[j]==2).any() and (y[j]!=2).any():
        from sklearn.metrics import average_precision_score
        w=np.where(y[j]==2,.083/np.mean(y[j]==2),.917/np.mean(y[j]!=2))
        met["AP_083"]=average_precision_score(y[j]==2,p[j,2],sample_weight=w)
    return met
