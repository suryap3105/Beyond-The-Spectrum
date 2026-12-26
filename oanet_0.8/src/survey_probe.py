from fetch import *
with run(3,"3.3-probe"):
    b=pd.read_parquet(PROC/"bts.parquet")
    q=b[b.request & b.year.eq(2020)].sort_values("mjd").iloc[:40]
    for ids in [list(q.oid)[:1],list(q.oid)]:
        sql="SELECT oid,mjd,fid,pid,ra,dec,isdiffpos,dubious,magpsf,sigmapsf,rb FROM ztf.detection WHERE oid IN ("+",".join("'"+o+"'" for o in ids)+") AND fid IN (1,2) AND mjd >= 58700 AND mjd < 59400"
        try:
            with client() as s:
                r=s.get(TAP,params=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=200000,QUERY=sql),timeout=(10,25))
            print(len(ids),r.status_code,len(r.content),r.text[:275],flush=True)
        except Exception as e:print(str(e)[:160])
