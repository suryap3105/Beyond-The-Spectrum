"""Construct identical parent-indexed observation arms and inference regimes."""
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
from v98_curves import EMPTY
from v98_features import draws,view
from v98_forced import combine
from v98_protocol import CACHE, ROOT, sha

VIEWS=["full","unknown_z","early","sparse","g_only","r_only"]
BANK=CACHE/"bank"


def run(arm):
    BANK.mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    forced={} if arm=="A" else joblib.load(CACHE/"forced_curves.joblib")
    source=sha(CACHE/("curves.joblib" if arm=="A" else "forced_curves.joblib"))
    for name in (VIEWS if arm=="A" else ["full","unknown_z"]):
        dest=BANK/(arm+"_"+name+".npz")
        if dest.exists():
            with np.load(dest) as previous:
                if arm=="A" or ("source_sha" in previous and str(previous["source_sha"])==source):continue
        arr=[];coverage=[]
        for oid,r in h.iterrows():
            d=curves[oid]["full"];early=curves[oid]["early"]
            f=forced.get(oid,EMPTY)
            a=view(d,early,name) if arm=="A" else f if arm=="B" else combine(d,f)
            z=np.nan if name=="unknown_z" else r.redshift
            arr.append(draws(a,z,r.MWEBV))
            coverage.append([len(a),np.floor(a[:,0]).size and np.unique(np.floor(a[:,0])).size,
                     np.ptp(a[:,0]) if len(a)>1 else 0.,
                     np.nanmax(a[:,2]) if len(a) else np.nan])
        tmp=dest.with_suffix(".partial")
        with tmp.open("wb") as file:np.savez_compressed(file,ids=h.index.to_numpy(str),features=np.stack(arr),coverage=coverage,source_sha=source)
        tmp.replace(dest)
        print(arm,name,len(arr),flush=True)


if __name__=="__main__":
    import sys
    for arm in sys.argv[1:]:run(arm)
