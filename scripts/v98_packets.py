"""Recover public native forced-flux histories via individual DESY alert packets."""
import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from v97_ztf_data import raw_file
from v98_protocol import CACHE, OLD, ROOT, csv

API = "https://ampel-ztf.zeuthen.desy.de/api/ztf/archive/v3/alert/"
LOCAL = threading.local()


def readrows(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes())


def representatives(rows):
    # Latest available packet covers preceding visits. One packet per 25-day lookback
    # window limits repeated archive traffic. Epochs not in available histories stay missing.
    dated=sorted([(float(d["mjd"]),str(d["candid"])) for d in rows if d.get("mjd",0)>=60060 and str(d.get("candid","")).isdigit()],reverse=True)
    result=[]
    for t,c in dated:
        if not result or t <= result[-1][0]-25:result.append((t,c))
    return result


def fetch(job):
    oid,c=job
    path=CACHE/"packets"/(oid+"_"+c+".json.gz")
    if path.is_file():return
    if not hasattr(LOCAL,"http"):LOCAL.http=requests.Session()
    for attempt in range(4):
        try:
            r=LOCAL.http.get(API+c,params={"with_history":"true","with_cutouts":"false"},timeout=(8,35))
            if r.status_code==404:
                record=dict(object_id=oid,candid=c,status=404,rows=[])
            else:
                r.raise_for_status()
                alert=r.json()
                if alert["objectId"]!=oid or str(alert["candid"])!=c:
                    record=dict(object_id=oid,candid=c,status="association mismatch",returned_id=alert["objectId"],rows=[])
                else:
                    record=dict(object_id=oid,candid=c,status=200,ra=alert["candidate"]["ra"],dec=alert["candidate"]["dec"],
                                schema=alert.get("schemavsn"),rows=alert.get("fp_hists") or [])
            tmp=path.with_suffix(".partial")
            tmp.write_bytes(gzip.compress(json.dumps(record).encode(),mtime=0));tmp.replace(path)
            return
        except (requests.RequestException,ValueError,KeyError) as err:
            if attempt==3:return (oid,c,str(err)[:250])
            response=getattr(err,"response",None)
            delay=response.headers.get("Retry-After","") if response is not None else ""
            time.sleep(min(90,int(delay)) if delay.isdigit() else 2**attempt)


def run():
    (CACHE/"packets").mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(OLD/"manifest.csv").query("sample!='temporal'")
    jobs=[]
    manifest=ROOT/"acquisition/packet_requests.csv"
    for name,ids in ([] if manifest.exists() else [("historical",h.object_id),*((n,pd.read_csv(ROOT/"lineage"/(n+".csv")).query("reason.isna()",engine="python").object_id) for n in ("expansion","future"))]):
        for oid in ids:
            p=raw_file(oid) if name=="historical" else CACHE/"alerts"/(oid+".json.gz")
            if p and p.exists():
                jobs.extend((oid,c) for _,c in representatives(readrows(p)))
    if manifest.exists():jobs=list(pd.read_csv(manifest,dtype=str).itertuples(index=False,name=None))
    else:
        jobs=list(dict.fromkeys(jobs))
        csv(pd.DataFrame(jobs,columns=["object_id","candid"]),"acquisition/packet_requests.csv")
    pending=[j for j in jobs if not (CACHE/"packets"/("_".join(j)+".json.gz")).exists()]
    print("Archive packets",len(jobs),"pending",len(pending),flush=True)
    for workers in (6,2):
        failures=[]
        with ThreadPoolExecutor(workers) as pool:
            for i,result in enumerate(pool.map(fetch,pending)):
                if result:failures.append(result)
                if i%500==0:print(i+1,"/",len(pending),flush=True)
        pending=[(a,b) for a,b,_ in failures]
        if not pending:break
    csv(pd.DataFrame(failures,columns=["object_id","candid","error"]),"acquisition/packet_failures.csv")

if __name__=="__main__":
    run()
