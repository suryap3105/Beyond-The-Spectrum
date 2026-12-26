"""Retrieve only historical photometry. No model or label queries."""
from screen import *
import requests,io
LIMIT="https://tap.alerce.online/tap/sync"
START=61200

def candidates():
    x=pd.read_csv(D/"identity/screen.csv",keep_default_na=False)
    x=x[x.source.eq("BTS")&x.status.eq("screen_clear")&x.subtype.ne("other")]
    assert x.oid.is_unique and x.oid.str.fullmatch("ZTF[0-9]{2}[a-z]{7}").all()
    assert x.epoch.ge(START+90).all() and x.epoch.lt(STOP).all()
    return x

def query():
    ids=candidates().oid
    return ("SELECT oid,mjd,fid,pid,ra,dec,isdiffpos,dubious,magpsf,sigmapsf,rb FROM ztf.detection WHERE oid IN ("+
            ",".join("'"+o+"'" for o in ids)+") AND fid IN (1,2) AND mjd >= 61200 AND mjd < 61375")

def download():
    response=requests.get(LIMIT,params=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=25000,QUERY=query()),timeout=(16,80))
    response.raise_for_status()
    body=response.content.replace(b"\r\r\n",b"\n")
    data=pd.read_csv(io.BytesIO(body),dtype={"pid":str})
    assert set(data.oid)<=set(candidates().oid) and len(data)<25000
    assert data.mjd.ge(START).all() and data.mjd.lt(STOP).all()
    with (RAW/"detections.csv").open("xb") as f:f.write(body)
    print(len(data),"detections",data.oid.nunique(),"distinct objects")

if __name__=="__main__":download()
