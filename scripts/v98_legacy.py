"""Match the frozen PHASE physical representation to the new parents and shared splits."""
import joblib
import numpy as np
import pandas as pd
from v97_ztf_bank import physical as old_physical
from v98_curves import frame
from v98_features import view as make_view
from v98_protocol import CACHE,ROOT,OLD


def values(oid,h,curve,view):
    row=h.copy();row["object_id"]=oid;row["survey"]="ZTF";row["ebverr"]=.01
    row["zerr"]=.001
    if view=="unknown_z":row["redshift"]=row["zerr"]=np.nan
    return old_physical(row,frame(curve))[0]


def run():
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    for view in ["full","unknown_z","early","sparse","g_only","r_only"]:
        path=CACHE/"bank"/("legacy_"+view+".pkl.gz")
        if path.exists():continue
        source=pd.read_pickle(OLD/"matrices"/(view+"_PHASE.pkl.gz"))
        cols=pd.read_pickle(OLD/"matrices"/(("unknown_z" if view=="unknown_z" else "full")+"_PHASE.pkl.gz")).columns
        data=source.reindex(index=h.index,columns=cols).astype(np.float32)
        ids=h.index.difference(source.index)
        if view not in ("full","unknown_z"):
            # Frozen stress matrices were generated for eligible historical parents only.
            ids=h.index[data.isna().all(axis=1)]
        records={}
        for oid in ids:
            c=curves[oid]
            a=make_view(c["full"],c["early"],view)
            records[oid]=values(oid,h.loc[oid],a,view)
        if records:
            add=pd.DataFrame.from_dict(records,orient="index").reindex(index=ids,columns=cols).astype(np.float32)
            data.loc[ids]=add
        data.to_pickle(path,compression={"method":"gzip","mtime":0})
        print("legacy",view,len(ids),flush=True)


if __name__=="__main__":run()
