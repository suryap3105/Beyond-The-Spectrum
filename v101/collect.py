"""Snapshot BTS and fetch public per-object ALeRCE alerts, never observational labels from the audit."""
import sys, io, gzip, json, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
V=HERE.parent/"v10"
sys.path.insert(0,str(V))
from cohort import protected,sky,veto,aliases
from v96_census import sexagesimal
from v8_fetch import family
BASE=HERE/"sources"
BTS="https://sites.astro.caltech.edu/ztf/bts/explorer.php"
BROKER="https://api.alerce.online/ztf/v1/objects/{}/detections"
TYPES=["SN Ib","SN Ic","SN IIb","SN Ic-BL","SN Ib/c","SN Ibn","SN Ib-pec"]
LIMIT=2*np.sin(np.deg2rad(3/3600)/2)
def registry():
    BASE.mkdir(exist_ok=True)
    fn=BASE/"bts_to_2024.csv"
    if not fn.exists():
        r=requests.get(BTS,params=dict(f="s",format="csv",startpeakdate="2018-01-01",endpeakdate="2024-12-31",subsample="sn"),timeout=100)
        r.raise_for_status()
        if b"ZTFID,IAUID" not in r.content[:100]:raise ValueError("Unexpected BTS response")
        fn.write_bytes(r.content)
    b=pd.read_csv(fn).rename(columns={"ZTFID":"object_id","type":"subtype"}).set_index("object_id")
    b=b[b.index.str.fullmatch(r"ZTF\d{2}[a-z]{7}") & b.IAUID.str.fullmatch(r"(SN|AT)20\d\d[a-z]+",na=False)].copy()
    b["parent"]=b.IAUID.str[2:]
    b["truth"]=b.subtype.map(lambda t:family(str(t)))
    b["ra"]=b.RA.map(lambda t:15*sexagesimal(t))
    b["dec"]=b.Dec.map(sexagesimal)
    b["peak"]=pd.to_numeric(b.peakt,errors="coerce")+57999.5
    b["redshift"]=pd.to_numeric(b.redshift,errors="coerce")
    b["MWEBV"]=pd.to_numeric(b.A_V,errors="coerce")/3.1
    h=pd.read_csv(V/"features/cohort.csv",index_col="object_id")
    h["aliases"]=h.index+"|"+h.parent
    b["primary_match"]=veto(b,h)
    b["protected"]=veto(b,protected())
    others=pd.concat([pd.read_csv(V/"features/nuclear.csv",index_col=0),
        pd.read_csv(V/"results/IIb_screen.csv",index_col=0),pd.read_csv(V/"results/yse_screen.csv",index_col=0)])
    others["aliases"]=others.index+"|"+others.parent
    b["other_archive"]=veto(b,others)
    b["ambiguous"]=b.index.duplicated(False)|b.parent.duplicated(False)|(cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]<=LIMIT)
    b["eligible"]=(~b[["primary_match","protected","other_archive","ambiguous"]].any(axis=1)
      &b.peak.between(58119,60675)&b.truth.isin(["Ia","II","Ibc"])&b.MWEBV.between(0,4))
    b.to_csv(BASE/"bts_screen.csv")
    print("Historical parent screen",len(b),b[b.eligible].groupby(["truth"]).size().to_dict(),flush=True)
    print(b[b.eligible].subtype.value_counts().to_dict(),flush=True)
    return b
def picks(b):
    c=b[b.eligible].copy()
    case=c[c.subtype.isin(TYPES)]
    # Balance the acquisition by peak year, using only historical covariates.
    pool=c[~c.subtype.isin(TYPES)]
    out=[case]
    for yr,group in case.groupby(np.floor((case.peak-58119)/365.25)):
        for target,ratio in [("Ia",2),("II",1)]:
            avail=pool[pool.truth.eq(target)&np.floor((pool.peak-58119)/365.25).eq(yr)]
            out.append(avail.sample(min(len(group)*ratio,len(avail)),random_state=10101+int(yr)))
    return pd.concat(out)
def fetch(oid):
    path=BASE/"alerts"/(oid+".json.gz")
    if path.exists():return "cached"
    for k in range(3):
        try:
            r=requests.get(BROKER.format(oid),timeout=(8,26))
            if r.status_code==404:return "unavailable"
            if r.status_code==429:
                time.sleep(20)
                continue
            r.raise_for_status()
            if not isinstance(r.json(),list):raise ValueError("Unexpected photometry payload")
            path.write_bytes(gzip.compress(r.content,mtime=0))
            time.sleep(.25)
            return "ok"
        except (ValueError,requests.RequestException) as e:
            if k==2:return type(e).__name__
            time.sleep(2**k)
    return "rate limited"
if __name__=="__main__":
    b=registry()
    chosen=picks(b)
    print("Proposed public light curves",len(chosen),flush=True)
    if "--fetch" in sys.argv:
        (BASE/"alerts").mkdir(exist_ok=True)
        with ThreadPoolExecutor(3) as p:
            status=[]
            for i,st in enumerate(p.map(fetch,chosen.index)):
                status.append(st)
                if (i+1)%40==0:print(i+1,pd.Series(status).value_counts().to_dict(),flush=True)
        chosen.assign(status=status).to_csv(BASE/"intake.csv")
        print("Done",pd.Series(status).value_counts().to_dict(),flush=True)
