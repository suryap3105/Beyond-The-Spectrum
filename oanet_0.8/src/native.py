"""Read-only original H/B inference on a supplied input table. Uses archived Python 3.12."""
from approved import *
import pandas as pd, numpy as np
def predict(q):
    os.environ["NUMBA_CACHE_DIR"]=str(ROOT/".cache/numba")
    sys.modules.pop("common",None)
    sys.path.insert(0,str(P/"v10_n8"))
    import inference
    q=q.sort_values(["oid","mjd","pid"])
    meta=q.drop_duplicates("oid").set_index("oid")[["ebv","trigger"]]
    curves={o:a[["mjd","band","flux","sigma"]].to_numpy(float) for o,a in q.groupby("oid")}
    a,h=inference.raw_inputs(meta,curves)
    z=inference.frozen(a,h)[0][["A","B"]].rename(columns={"A":"H"})
    z["supported"]=h.notna().all(axis=1)&a.sn3.ge(2)&a.nights.ge(2)
    return z
if __name__=="__main__":
    approved()
    with run(5,"5.1-legacy",PLAN):
        q=pd.read_csv(ROOT/"runs/tmp/native_dev.csv",float_precision="round_trip",dtype={"pid":str})
        if q.peak_year.max()>2023:raise ValueError("Development years required")
        save(predict(q),"native_development.csv",True)
