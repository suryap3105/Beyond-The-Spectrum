"""Per-parent feature extraction. No population fitting here."""
from approved import *
from villar import fit,combine
from phase4 import development
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor

def extract(item):
    parent,t=item
    curves={band:fit(*t[t[:,1]==j][:,[0,2,3]].T) for j,band in enumerate(("g","r"))}
    g,r=curves.values()
    data=dict(parent=parent,g_status=g.status,r_status=r.status)
    data.update(combine(g,r))
    data.update(combine(g,r,True))
    return data

def vectors(q):
    return {p:v[["mjd","band","flux","sigma"]].to_numpy(float) for p,v in q.sort_values(["parent","mjd","pid"]).groupby("parent")}
def compute(items):
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[]
        for i,row in enumerate(pool.map(extract,items,chunksize=15)):
            rows.append(row)
            if (i+1)%1000==0:print("Parent fits",i+1,flush=True)
    return pd.DataFrame(rows).set_index("parent",verify_integrity=True)

def process():
    q=development()
    phot=compute(vectors(q).items())
    meta=q.drop_duplicates("parent").set_index("parent")[["oid","peak_year","family","type","source","trigger"]]
    meta["last"]=q.groupby("parent").mjd.max()
    meta["span"]=meta["last"]-meta.trigger
    for j in (0,1):
        meta["peak"+str(j)]=q[q.band==j].groupby("parent").magpsf.min()
    t=meta.join(phot,validate="one_to_one").sort_index()
    assert len(t)==len(phot) and not t[["peak0","peak1","span","g_status","r_status"]].isna().any().any()
    t.to_parquet("data/processed/dev_features.parquet")
    save(t.groupby(["peak_year","g_status","r_status"]).size().reset_index(name="N"),"villar_support.csv")
    print(pd.crosstab(t.g_status,t.r_status))
if __name__=="__main__":
    approved()
    with run(5,"5.2-curve-fits",PLAN):process()
