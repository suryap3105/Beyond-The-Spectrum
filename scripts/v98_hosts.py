"""Photometry-only SDSS DR16 host association with explicit ambiguity and epoch checks."""
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from v98_protocol import CACHE, ROOT, csv

URL="https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch"


def match(block):
    if not block.oid.str.fullmatch(r"ZTF[0-9]{2}[a-z]{7}").all():raise ValueError("Invalid public object name")
    values=",".join(f"('{r.oid}',{r.ra:.9f},{r.dec:.9f})" for r in block.itertuples())
    query=f"""SELECT t.oid,p.objID AS obj_id,p.ra,p.dec,p.g,p.r,p.i,p.err_g,p.err_r,p.err_i,
    p.petroRad_r AS radius,n.distance*60 AS separation
    FROM (VALUES {values}) AS t(oid,ra,dec)
    CROSS APPLY dbo.fGetNearbyObjEq(t.ra,t.dec,0.5) n
    JOIN PhotoObjAll p ON p.objID=n.objID WHERE p.type=3 AND p.clean=1 AND p.mode=1"""
    for attempt in range(3):
        try:
            r=requests.get(URL,params={"cmd":query,"format":"csv"},timeout=50)
            r.raise_for_status()
            data=pd.read_csv(io.BytesIO(r.content),comment="#",dtype={"obj_id":str})
            if "separation" not in data:raise ValueError(r.text[:600])
            return data
        except (requests.RequestException,ValueError):
            if attempt==2:raise
            time.sleep(3*(attempt+1))


def run():
    h=pd.read_csv(ROOT/"lineage/parents.csv",usecols=["object_id","ra","dec"]).rename(columns={"object_id":"oid"})
    path=CACHE/"sdss";path.mkdir(exist_ok=True)
    def batch(start):
        dest=path/f"dr16_{start}.csv.gz"
        if not dest.exists():
            match(h.iloc[start:start+40]).to_csv(dest,index=False)
        return pd.read_csv(dest,dtype={"obj_id":str})
    with ThreadPoolExecutor(3) as pool:
        joined=pd.concat(list(pool.map(batch,range(0,len(h),40))),ignore_index=True)
    joined=joined[joined.radius.between(.3,45)&joined.r.between(8,24)].copy()
    joined["offset_radii"]=joined.separation/joined.radius
    joined=joined.sort_values(["oid","offset_radii"])
    best=joined.groupby("oid").head(1).copy()
    runner=joined.groupby("oid").nth(1).set_index("oid").offset_radii
    best["next_offset"]=best.oid.map(runner)
    best["accepted"]=(best.offset_radii<=1.5)&(best.next_offset.isna()|(best.next_offset>2*best.offset_radii))
    best["g_r"]=(best.g-best.r).where(best.err_g.between(0,.3)&best.err_r.between(0,.3))
    best["r_i"]=(best.r-best.i).where(best.err_r.between(0,.3)&best.err_i.between(0,.3))
    csv(h[["oid"]].merge(best,on="oid",how="left"),"acquisition/host_associations.csv.gz")


if __name__=="__main__":run()
