"""Construct and lock the native ZTF roster; retrieve public broker light curves."""
import argparse
import gzip
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from v96_census import SUPER,RAW,OUT as OLD,aliases,sexagesimal,family
from v96_bts import URL
from v97_common import OUT,save,dump

D=OUT/"ztf";D.mkdir(exist_ok=True)
CACHE=Path("data/phase_v97/ztf")
BTS_URL="https://sites.astro.caltech.edu/ztf/bts/explorer.php"
FRESH_QUERY=dict(f="s",format="csv",startpeakdate="2024-01-01",endpeakdate="2024-03-31",subsample="sn")
def fresh_catalog():
    r=requests.get(BTS_URL,params=FRESH_QUERY,timeout=90);r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))
def roster():
    from v8_inputs import coordinates,dust
    ids=pd.read_csv(OLD/"identity_records.csv.gz"); parents=pd.read_csv(OLD/"parents.csv.gz").set_index("parent")
    spec=pd.read_csv(SUPER).rename(columns={"NAME":"object_id","RA":"ra","DEC":"dec","CLASS":"subtype","Z":"redshift"})
    folds=pd.read_csv(RAW/"superphot_published_probs.csv",usecols=["Name","Fold"]).rename(columns={"Name":"object_id","Fold":"fold"})
    spec=spec.merge(folds,validate="one_to_one")
    reg=ids[ids.source.eq("Superphot+")].set_index("object_id")
    spec["parent"]=spec.object_id.map(reg.parent);spec["truth"]=spec.subtype.map(family)
    allowed={"historical ZTF training","phase95 real"}
    meta=parents.loc[spec.parent]
    spec["reason"]=["historical evaluation, other domain or control" if set(str(s).split("|"))-allowed-{"nan",""} else "" for s in meta.roles]
    spec.loc[meta.conflict.notna().values,"reason"]="ambiguous identity or conflicting taxonomy"
    spec["five"]=spec.subtype.map({"SN Ia":"Ia","SN II":"II","SN IIn":"IIn","SLSN-I":"SLSN-I","SN Ibc":"Ibc","SN Ib/c":"Ibc"}).fillna(spec.truth)
    spec.loc[spec.five.eq(""),"reason"]="outside five-family taxonomy"
    spec.loc[spec.parent.duplicated(False),"reason"]="duplicate physical parent"
    spec["sample"]="development"
    ledger=spec.copy()
    # Remove the label column at ingestion; fresh truth is joined in a separate post-lock stage.
    raw=fresh_catalog()[["ZTFID","IAUID","RA","Dec","redshift","peakt"]].rename(columns={"ZTFID":"object_id"})
    raw["ra"]=raw.RA.map(lambda s:15*sexagesimal(s));raw["dec"]=raw.Dec.map(sexagesimal)
    raw["parent"]=[next(iter(aliases(s)),z.lower()) for s,z in zip(raw.IAUID,raw.object_id)]
    idx=set(k for s in ids.aliases for k in aliases(s));prior=ids.dropna(subset=["ra","dec"])
    co=coordinates(raw);_,dist,_=co.match_to_catalog_sky(coordinates(prior))
    _,peer,_=co.match_to_catalog_sky(co,nthneighbor=2)
    raw["reason"]=np.where(raw.object_id.str.match(r"^ZTF24[a-z]{7}$"),"","earlier or ambiguous discovery")
    blocked=[bool(aliases(a,b)&idx) for a,b in zip(raw.object_id,raw.IAUID)]
    raw.loc[np.array(blocked)|(dist.arcsec<=3)|(peer.arcsec<=3)|raw.parent.duplicated(False),"reason"]="historical, alias or coordinate overlap"
    raw=raw.assign(fold=-1,sample="temporal",truth="",subtype="")
    ledger=pd.concat([ledger,raw],ignore_index=True)
    ledger["redshift"]=pd.to_numeric(ledger.redshift,errors="coerce")
    ledger["zerr"]=np.where(ledger.redshift.gt(0),.001,np.nan)
    ledger["MWEBV"]=dust(coordinates(ledger));ledger["ebverr"]=.01
    save(ledger,"ztf/intake.csv")
    print(ledger.groupby(["sample","reason"]).size(),flush=True)

def paths(oid):
    return [Path("data/phase_v8/alerts")/(oid+".json"),RAW/"ztf"/(oid+".json.gz"),CACHE/(oid+".json.gz")]
def raw_file(oid):return next((p for p in paths(oid) if p.is_file()),None)
def available_ids():
    """Enumerate directory entries once per pass, including successful empty responses."""
    return {p.name.split(".",1)[0] for directory in (Path("data/phase_v8/alerts"),RAW/"ztf",CACHE)
            for p in directory.glob("*.json*") if p.name.endswith((".json",".json.gz"))}
def get(oid):
    p=raw_file(oid)
    if p:return oid,str(p),"cached"
    dest=paths(oid)[-1]
    for attempt in range(4):
        try:
            r=requests.get(URL.format(oid),timeout=(8,25))
            if r.status_code==404:return oid,"","404"
            r.raise_for_status()
            a=r.json()
            if not isinstance(a,list):raise ValueError("Invalid broker response")
            tmp=dest.with_suffix(".partial");tmp.write_bytes(gzip.compress(r.content,compresslevel=4,mtime=0));tmp.replace(dest)
            return oid,str(dest),"retrieved"
        except (ValueError,requests.RequestException) as exc:
            if attempt==3:return oid,"",str(exc)[:130]
            time.sleep(2**attempt)
def acquire():
    CACHE.mkdir(parents=True,exist_ok=True)
    h=pd.read_csv(D/"intake.csv",keep_default_na=False).query("reason==''")
    with ThreadPoolExecutor(10) as pool:
        status=[]
        for i,r in enumerate(pool.map(get,h.object_id)):
            status.append(r)
            if i%250==0:print(i+1,"/",len(h),flush=True)
    save(pd.DataFrame(status,columns=["object_id","path","status"]),"ztf/broker_requests.csv")
def measurements(oid,ra,dec):
    path=raw_file(oid)
    if not path:return pd.DataFrame()
    data=json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())
    out=[]
    for d in data:
        if d.get("fid") not in (1,2) or d.get("rb") is None or d["rb"]<.55:continue
        sign=str(d.get("isdiffpos")).lower()
        if sign not in ("1","t","true","0","-1","f","false"):continue
        vals=[d.get(k) for k in ("mjd","ra","dec","magpsf","sigmapsf")]
        if any(v is None for v in vals) or not np.isfinite(vals).all():continue
        t,a,b,mag,sig=vals
        if sig<=0 or not 0<mag<40:continue
        if np.hypot(((a-ra+180)%360-180)*np.cos(np.deg2rad(dec)),b-dec)*3600>3:continue
        amp=10**(.4*(27.5-mag))
        out.append((t,"gr"[d["fid"]-1],amp if sign in ("1","t","true") else -amp,.4*np.log(10)*sig*amp))
    return pd.DataFrame(out,columns=["mjd","band","flux","error"]).drop_duplicates().sort_values("mjd")
def prepare():
    h=pd.read_csv(D/"intake.csv")
    visits=[]; early=[];summary=[]
    for r in h[h.reason.isna()].itertuples():
        p=measurements(r.object_id,r.ra,r.dec)
        red=p[(p.band=="r")&(p.flux>=4*p.error)] if len(p) else p
        if red.empty:summary.append((r.object_id,"missing flux or r anchor",np.nan,0,0,0));continue
        epoch=red.loc[red.flux.idxmax(),"mjd"]
        w=p[p.mjd.between(epoch-50,epoch+180,inclusive="left")]
        ns=np.floor(w.mjd).nunique()
        enough=all(np.floor(w.loc[w.band.eq(b),"mjd"]).nunique()>=3 for b in "gr") and ns>=8 and w.mjd.max()-w.mjd.min()>=12 and (w[w.band.eq("g")].flux>=3*w[w.band.eq("g")].error).any()
        summary.append((r.object_id,"pass" if enough else "full-curve quality",epoch,ns,len(w),w.band.nunique()))
        if enough:
            visits.append(w.assign(object_id=r.object_id))
            early.append(p[p.mjd<=p.mjd.min()+14].assign(object_id=r.object_id))
    q=pd.DataFrame(summary,columns=["object_id","quality","epoch","nights","visits","filters"])
    screen=h.merge(q,on="object_id",how="left",validate="one_to_one")
    save(screen,"ztf/screen.csv")
    use=screen[screen.quality.eq("pass")].copy().assign(system="ztf",survey="ZTF",role=lambda t:t["sample"])
    if not use.parent.is_unique:raise ValueError("Repeated physical parent")
    save(use,"ztf/hosts.csv")
    save(pd.concat(visits),"ztf/visits.csv.gz");save(pd.concat(early),"ztf/early.csv.gz")
    print(use.groupby("sample").size(),flush=True)
if __name__=="__main__":
    import sys
    for stage in sys.argv[1:]: {"intake":roster,"fetch":acquire,"prepare":prepare}[stage]()
