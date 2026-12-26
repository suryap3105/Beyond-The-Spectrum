"""Anonymous alert retrieval, reusing prior ALeRCE responses and filling missing episodes through Fink."""
from fetch import *
FINK="https://api.ztf.fink-portal.org/api/v1/objects"
FIELDS="oid mjd fid pid ra dec isdiffpos dubious magpsf sigmapsf rb".split()
def local():
    b=pd.read_parquet(PROC/"bts.parquet")
    q=b[b.request].drop_duplicates("oid").set_index("oid")
    folder=RAW/"local"
    folder.mkdir(exist_ok=True)
    items=[]
    chunks=[]
    for root in sorted(P.glob("v10*")):
        for f in sorted((root/"sources").rglob("*.csv.gz")):
            with gzip.open(f) as h:
                if not set(FIELDS)<=set(h.readline().decode("utf8",errors="ignore").strip().split(",")):continue
            a=pd.read_csv(f,usecols=FIELDS,dtype={"pid":str},low_memory=False)
            a=a[a.oid.isin(q.index)]
            if not len(a):continue
            items.append(dict(path=f.relative_to(P).as_posix(),used=len(a)))
            chunks.append(a)
    v=pd.concat(chunks,ignore_index=True)
    v=v.drop_duplicates(["oid","pid","fid"]).copy()
    v["source"]="ALeRCE"
    v["isdiffpos"]=v.isdiffpos.astype(str)
    v["dubious"]=v.dubious.astype(str)
    v.to_parquet(folder/"alerce.parquet",index=False)
    save(pd.DataFrame(items),"cached_alert_files.csv")
    count=v[(v.mjd-v.oid.map(q.mjd)).between(-60,90)&v.fid.isin([1,2])].groupby("oid").size()
    ids=sorted(q.index[~q.index.isin(count.index)])
    write(RAW/"fink_ids.txt","\n".join(ids))
    print("Local episodes",len(count),"Fink requests",len(ids))
def get(pair):
    i,ids=pair
    assert all(re.fullmatch(r"ZTF[0-9]{2}[a-z]{7}",x) for x in ids)
    file=RAW/"fink"/f"{i:04d}.csv.gz"
    meta=file.with_suffix(".json")
    params={"objectId":",".join(ids),"output-format":"csv","columns":"i:objectId,i:jd,i:fid,i:pid,i:ra,i:dec,i:isdiffpos,i:magpsf,i:sigmapsf,i:rb"}
    if file.exists() and meta.exists():
        row=json.loads(meta.read_text())
        assert row["params"]==params
        return row
    if "--download" not in sys.argv:raise FileNotFoundError(file)
    failures=[]
    for step in [len(ids),25,10]:
        try:
            payload=[]
            with client() as session:
                for j in range(0,len(ids),step):
                    sub=ids[j:j+step]
                    r=session.post(FINK,json={**params,"objectId":",".join(sub)},timeout=(12,60))
                    r.raise_for_status()
                    if len(r.content.strip())>0:
                        q=pd.read_csv(io.BytesIO(r.content),dtype={"i:pid":str})
                        if not q.empty:
                            assert set(q["i:objectId"])<=set(sub)
                            payload.append(r.content)
                    time.sleep(.75)
            header=params["columns"].split(",")
            if payload:
                first=payload[0].splitlines()[0]
                assert all(p.splitlines()[0]==first for p in payload)
                raw=first+b"\n"+b"\n".join(p.partition(b"\n")[2].strip() for p in payload)+b"\n"
            else:raw=(",".join(header)+"\n").encode()
            a=pd.read_csv(io.BytesIO(raw),dtype={"i:pid":str})
            assert set(a.columns)==set(header)
            row=dict(batch=i,source=FINK,params=params,utc=now(),requested=len(ids),returned=a["i:objectId"].nunique(),
                     rows=len(a),failures=failures,step=step)
            file.write_bytes(gzip.compress(raw,mtime=0))
            write(meta,json.dumps(row,indent=2))
            return row
        except Exception as e:
            failures.append(str(e)[:130])
            time.sleep(3)
    write(file.with_suffix(".failed"),json.dumps(dict(ids=ids,errors=failures)))
    return dict(batch=i,source="failed",requested=len(ids),returned=0,rows=0,failures=failures)
def supplement():
    ids=(RAW/"fink_ids.txt").read_text().splitlines()
    (RAW/"fink").mkdir(exist_ok=True)
    parts=list(enumerate([ids[j:j+75] for j in range(0,len(ids),75)]))
    rows=[]
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(get,parts):
            rows.append(r)
            print(r["batch"],r["returned"],r["rows"],r["failures"],flush=True)
    df=pd.DataFrame(rows).drop(columns=["params"],errors="ignore")
    save(df,"fink_batches.csv")
    if (df.source=="failed").any():raise RuntimeError("Failed Fink batches")
def merge():
    a=pd.read_parquet(RAW/"local/alerce.parquet")
    ids=(RAW/"fink_ids.txt").read_text().splitlines()
    a=a[~a.oid.isin(ids)]
    pieces=[a]
    for f in sorted((RAW/"fink").glob("*.csv.gz")):
        b=pd.read_csv(f,dtype={"i:pid":str}).rename(columns=lambda s:s.removeprefix("i:"))
        if b.empty:continue
        b=b.rename(columns={"objectId":"oid"})
        b["mjd"]=b.jd-2400000.5
        b["source"]="Fink"
        b["dubious"]="unavailable"
        pieces.append(b[FIELDS+["source"]])
    v=pd.concat(pieces,ignore_index=True)
    assert v.groupby("oid").source.nunique().max()==1
    v["isdiffpos"]=v.isdiffpos.astype(str)
    v["dubious"]=v.dubious.astype(str)
    v.to_parquet(PROC/"broker_alerts.parquet",index=False)
    b=pd.read_parquet(PROC/"bts.parquet")
    target=b[b.request].drop_duplicates("oid")
    rows=[dict(source="ALeRCE cache",requested=len(target)-len(ids),returned=a.oid.nunique(),rows=len(a))]
    q=v[v.source=="Fink"]
    rows.append(dict(source="Fink",requested=len(ids),returned=q.oid.nunique(),rows=len(q)))
    save(pd.DataFrame(rows),"alert_batches.csv")
    print(rows)
if __name__=="__main__":
    with run(3,"3.3-recovery"):
        if "local" in sys.argv:local()
        else:
            supplement()
            merge()
