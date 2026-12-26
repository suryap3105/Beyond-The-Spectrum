"""Extract the same frozen representation from native flux series in each cohort."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v7_data import OUT,V6,verify
from src.models.phase_v7_features import NAMES,extract,response_parameters

HIST={"cfa":("runs/peak_transfer","cfa"),"csp":("runs/peak_transfer","csp"),
      "primary23":("runs/peak_transfer","external"),"host45":("runs/peak_transfer/host_sensitivity","external"),
      "opened44":("runs/sparse_ii","external")}


def historic(cohort):
    base,name=HIST[cohort];base=Path(base)
    p=pd.read_csv(base/(name+"_phot.csv.gz"))
    h=pd.read_csv(base/(name+"_hosts.csv"),index_col="object_id")
    if cohort in ("primary23","host45"):
        ids=pd.read_csv(V6/"historical_cases.csv",usecols=["cohort","object_id"]).query("cohort==@cohort").object_id
    elif cohort=="opened44": ids=pd.read_csv(V6/"opened_44.csv",usecols=["object_id"]).object_id
    else: ids=h.index
    h=h.loc[ids].copy()
    p=p[p.object_id.isin(h.index)].copy()
    # These copies are the already-windowed native measurements used by the archived comparators.
    p["flux"]=10**(.4*(27.5-p.mag-p.band.map({"B":-.09,"V":.02,"r":0.,"i":0.})))
    p["error"]=p.flux*np.log(10)/2.5*p.err
    h["system"]="csp" if cohort=="csp" else "sloan"
    h["zerr"]=.001;h["ebverr"]=.01
    return h,p


def broad():
    h=pd.read_csv("results/phase_v5/broad_intake.csv",index_col="object_id")
    p=pd.read_csv("results/phase_v5/broad_ibc_photometry.csv.gz")
    p=p[p.native_band.isin(["r-Sloan","i-Sloan"])].copy()
    p["band"]=p.native_band.str[0]
    p["flux"]=10**(.4*(27.5-p.mag));p["error"]=p.flux*np.log(10)/2.5*p.err
    rp=p[p.band=="r"];h["epoch"]=rp.loc[rp.groupby("object_id").mag.idxmin()].set_index("object_id").mjd
    h["MWEBV"]=0.;h["ebverr"]=.1;h["zerr"]=.001;h["system"]="sloan"
    return h,p


def bank(hosts,phot):
    curves=response_parameters(pd.read_csv(OUT/"response_curves.csv.gz"))
    rows=[];diag=[];groups=phot.groupby("object_id")
    for oid,h in hosts.iterrows():
        x,q=extract(groups.get_group(oid),h,curves);rows.append(x);diag.append(q)
    return np.asarray(rows),pd.DataFrame(diag,index=hosts.index)


def run(role):
    verify(OUT/("partition_lock.json" if role=="train" else "model_lock.json"))
    if role in ("train","evaluation"):
        h=pd.read_csv(OUT/(role+"_hosts.csv"),index_col="object_id")
        p=pd.read_csv(OUT/(role+"_flux.csv.gz"))
    elif role=="broad5": h,p=broad()
    else: h,p=historic(role)
    arr,q=bank(h,p)
    np.savez_compressed(OUT/(role+"_bank.npz"),ids=np.array(h.index,dtype=str),names=np.array(NAMES),draws=arr)
    q.to_csv(OUT/(role+"_coverage.csv"))
    print(role,len(q),"feature banks",flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        for role in sys.argv[1:]:run(role)
