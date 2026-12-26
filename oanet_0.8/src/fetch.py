"""Anonymous public survey downloads. Replays use local response bytes by default."""
from common import *
import gzip, io, re, threading, requests
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
RAW=ROOT/"data/raw"
PROC=ROOT/"data/processed"
BTS="https://sites.astro.caltech.edu/ztf/bts/explorer.php"
TAP="https://tap.alerce.online/tap/sync"
def client():
    s=requests.Session()
    s.trust_env=False
    s.headers.update({"User-Agent":"OANet-research/0.8 (public survey analysis)"})
    return s
def catalog():
    target=RAW/"BTS.csv"
    if not target.exists():
        if "--download" not in sys.argv:raise FileNotFoundError(target)
        params=dict(f="s",format="csv",startpeakdate="2017-01-01",endpeakdate=now()[:10],subsample="all")
        with client() as s:
            r=s.get(BTS,params=params,timeout=(20,180))
            r.raise_for_status()
        q=pd.read_csv(io.BytesIO(r.content),low_memory=False)
        assert {"ZTFID","peakt","IAUID","type","peakfilt"}<=set(q) and len(q)>10000, r.text[:150]
        target.write_bytes(r.content)
        write(RAW/"BTS.json",json.dumps(dict(utc=now(),url=r.url,rows=len(q)),indent=2))
    q=pd.read_csv(target,low_memory=False)
    print(q.shape,q.type.value_counts().head(50),q.peakt.describe(),sep="\n")
    write(OUT/"BTS_source.json",(RAW/"BTS.json").read_text())
def classify(x):
    v=re.sub(r"^SN\s*","",str(x).strip())
    if v in {"Ib","Ic","Ic-BL","Ib/c"}:return "Ibc"
    if re.search("Ca-rich|Ca rich|Ca-strong",v,re.I):return "Ca-rich"
    if v.startswith(("Ibn","Icn")):return v[:3]
    if v.startswith("Ia"):return "Ia"
    if v.startswith("II"):return "II"
    return "other"
def roster():
    b=pd.read_csv(RAW/"BTS.csv",low_memory=False,keep_default_na=False)
    b["parent"]=b.IAUID.str.strip().str.lower().str.replace(r"^(sn|at)\s*","",regex=True)
    b["mjd"]=pd.to_numeric(b.peakt,errors="coerce")+57999.5
    b["year"]=pd.to_datetime(b.mjd,origin="1858-11-17",unit="D",errors="coerce").dt.year.astype("Int64")
    b["family"]=b.type.map(classify)
    b["classified"]=~b.type.str.strip().str.lower().isin(["","-","unknown","unclassified","nan"])
    b["request"]=b.classified & b.ZTFID.str.fullmatch(r"ZTF[0-9]{2}[a-z]{7}") & b.mjd.notna()
    b["candidate"]=b.type.str.match(r"^(?:SN |SLSN-|Ca-rich)") & b.request
    b["unique"]=~b.ZTFID.duplicated(False)&~b.parent.duplicated(False)&b.parent.str.fullmatch(r"20[12][0-9][a-z]+")
    b=b.rename(columns={"ZTFID":"oid"})
    b.to_parquet(PROC/"bts.parquet",index=False)
    save(b.groupby(["type","family","classified"],dropna=False).size().reset_index(name="records"),"bts_types.csv")
    tab=pd.crosstab(b.type,b.year)
    save(tab,"bts_type_year.csv",True)
    summary=pd.crosstab(b.loc[b.candidate,"year"],b.loc[b.candidate,"family"])
    save(summary,"bts_families.csv",True)
    print(summary.to_string(),b.candidate.sum(),b.classified.sum())
def tapbatch(pair):
    i,ids=pair
    assert all(re.fullmatch("ZTF[0-9]{2}[a-z]{7}",o) for o in ids)
    path=RAW/"alerts"/f"{i:04d}.csv.gz"
    meta=path.with_suffix(".json")
    sql="SELECT oid,mjd,fid,pid,ra,dec,isdiffpos,dubious,magpsf,sigmapsf,rb FROM ztf.detection WHERE oid IN ("+",".join("'"+o+"'" for o in ids)+") AND fid IN (1,2)"
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text())
        assert info["sql"]==sql
        return info
    if "--download" not in sys.argv:raise FileNotFoundError(path)
    data=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=200000,QUERY=sql)
    errors=[]
    for j,method in enumerate(["get","post","get"]):
        try:
            with client() as s:
                req=s.request(method,TAP,params=data if method=="get" else None,data=data if method=="post" else None,timeout=(15,100))
                req.raise_for_status()
            payload=req.content.replace(b"\r\r\n",b"\n")
            q=pd.read_csv(io.BytesIO(payload),dtype={"pid":str})
            assert set(q.oid)<=set(ids) and len(q)<200000 and {"sigmapsf","rb","dubious"}<=set(q)
            path.write_bytes(gzip.compress(payload,mtime=0))
            info=dict(batch=i,sql=sql,source=TAP,utc=now(),requested=len(ids),returned=q.oid.nunique(),
                      rows=len(q),method=method,failures=errors)
            write(meta,json.dumps(info))
            time.sleep(.65)
            return info
        except Exception as e:
            errors.append(str(e).split("?")[0][:120])
            time.sleep(2+3*j)
    write(path.with_suffix(".failed"),json.dumps(dict(errors=errors,sql=sql,utc=now())))
    return dict(batch=i,sql=sql,requested=len(ids),returned=0,rows=0,method="FAILED",failures=errors)
def fetch():
    b=pd.read_parquet(PROC/"bts.parquet")
    ids=sorted(set(b.loc[b.request,"oid"]))
    parts=list(enumerate([ids[i:i+100] for i in range(0,len(ids),100)]))
    (RAW/"alerts").mkdir(exist_ok=True)
    first=tapbatch(parts[0])
    print("First public batch",first["requested"],first["returned"],first["rows"],first["failures"],flush=True)
    if first["method"]=="FAILED":raise RuntimeError("Public TAP failed. See batch file.")
    log=[first]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(tapbatch,parts[1:]):
            log.append(row)
            if len(log)%20==0:print(len(log),"/",len(parts),flush=True)
    frame=pd.DataFrame(log).drop(columns=["sql"])
    save(frame,"alert_batches.csv")
    print(frame[["requested","returned","rows"]].sum())
    if (frame.method=="FAILED").any():raise RuntimeError("Incomplete public batches. Check manifest.")
if __name__=="__main__":
    for i,func in enumerate([catalog,roster,fetch],1):
        if str(i) in sys.argv or not any(x.isdigit() for x in sys.argv[1:]):
            with run(3,f"3.{i}"):
                func()
