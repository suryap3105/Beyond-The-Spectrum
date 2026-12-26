from fetch import *
with run(3,"3.3-fink-attributes"):
    b=pd.read_parquet(PROC/"bts.parquet")
    ids=list(b[b.request & b.year.eq(2024)].oid)[:10]
    payload={"objectId":",".join(ids),"output-format":"csv","columns":"i:objectId,i:jd,i:fid,i:pid,i:candid,i:ra,i:dec,i:isdiffpos,i:magpsf,i:sigmapsf,i:rb,i:drb"}
    with client() as s:
        r=s.post("https://api.ztf.fink-portal.org/api/v1/objects",json=payload,timeout=(12,60))
    print(r.status_code,len(r.content),r.text[:550])
    if r.ok: (RAW/"fink_probe.csv").write_bytes(r.content)
