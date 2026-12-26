"""Retrieve public ZTF alert fields in broker-supported batches and verify common detections."""
from concurrent.futures import ThreadPoolExecutor
import gzip,json,time
import numpy as np
import pandas as pd
import requests
from v97_common import save
from v97_ztf_data import D,CACHE,raw_file

ENDPOINT="https://api.ztf.fink-portal.org/api/v1/objects"
FIELDS=["objectId","candid","jd","fid","magpsf","sigmapsf","isdiffpos","ra","dec","rb"]
def batch(ids):
    body={"objectId":",".join(ids),"columns":",".join("i:"+k for k in FIELDS),"output-format":"json"}
    for attempt in range(3):
        try:
            r=requests.post(ENDPOINT,json=body,timeout=(10,120))
            if r.status_code==429:
                time.sleep(min(120,max(30,int(r.headers.get("Retry-After",60)))));continue
            r.raise_for_status();raw=r.json()
            if not isinstance(raw,list):raise ValueError("Expected native alert records")
            by={oid:[] for oid in ids}
            for row in raw:
                d={k:row.get("i:"+k) for k in FIELDS};oid=d.pop("objectId")
                if oid not in by:raise ValueError("Unrequested object")
                d["mjd"]=d.pop("jd")-2400000.5;d["candid"]=str(d["candid"]);d["broker"]="Fink";by[oid].append(d)
            return by
        except (requests.RequestException,ValueError) as exc:
            if attempt==2:raise
            time.sleep(4*(attempt+1))
    raise RuntimeError("Fink service asked to defer")

def verify_signs():
    from pathlib import Path
    ids=list(pd.read_csv(D/"broker_overlap.csv.gz").object_id.unique())
    signs={"t":1,"true":1,"1":1,"f":-1,"false":-1,"-1":-1,"0":-1}
    audit=[];queries=batch(ids)
    for k,rows in queries.items():
        path=raw_file(k)
        old=json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())
        original={str(r["candid"]):r for r in old if r.get("broker")!="Fink"}
        for r in rows:
            a=original.get(r["candid"])
            if not a:continue
            same_filter=r["fid"]==a["fid"]
            same_sign=signs[str(r["isdiffpos"]).lower()]==signs[str(a["isdiffpos"]).lower()]
            if not (same_filter and same_sign):raise ValueError("Broker native passband or subtraction-sign mismatch")
            audit.append((k,r["candid"],r["fid"],signs[str(r["isdiffpos"]).lower()]))
    if not audit:raise ValueError("No cross-broker detection verification")
    save(pd.DataFrame(audit,columns=["object_id","candid","verified_filter_id","verified_flux_sign"]),"ztf/broker_native_checks.csv.gz")
def run():
    hs=pd.read_csv(D/"roster.csv").query("reason.isna()",engine="python")
    ids=list(hs.object_id)
    existing=[k for k in ids if raw_file(k)]
    checks=[]
    for k,rows in batch(existing[:24]).items():
        p=raw_file(k);old=json.loads(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes())
        alerts={str(r["candid"]):r for r in old}
        for r in rows:
            a=alerts.get(r["candid"])
            if a is not None:
                dm=abs(r["magpsf"]-a["magpsf"]);de=abs(r["sigmapsf"]-a["sigmapsf"]);dt=abs(r["mjd"]-a["mjd"])
                if dm>.001 or de>.001 or dt>1e-4:raise ValueError("Broker measurement mismatch")
                checks.append((k,r["candid"],dm,de,dt))
    if not checks:raise ValueError("No independent shared detection verified")
    save(pd.DataFrame(checks,columns=["object_id","candid","absolute_mag_delta","absolute_error_delta","absolute_mjd_delta"]),"ztf/broker_overlap.csv.gz")
    missing=[k for k in ids if not raw_file(k)]
    logs=[]
    for ix in range(0,len(missing),40):
        group=missing[ix:ix+40]
        by=batch(group)
        for k,rows in by.items():
            dest=CACHE/(k+".json.gz")
            temp=dest.with_suffix(".bulkpart")
            temp.write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0));temp.replace(dest)
            logs.append((k,str(dest),"Fink" if rows else "Fink: no public detections returned"))
        if ix%400==0:print(ix,len(missing),flush=True)
    status=pd.DataFrame(logs,columns=["object_id","path","status"])
    pre=pd.DataFrame([(k,str(raw_file(k)),"archived broker response") for k in existing],columns=status.columns)
    table=pd.concat([pre,status],ignore_index=True)
    save(table,"ztf/broker_requests.csv");save(table[table.object_id.isin(hs.loc[hs["sample"]=="supplement","object_id"])],"ztf/supplement_requests.csv")
if __name__=="__main__":
    import sys
    verify_signs() if "verify-signs" in sys.argv else run()
