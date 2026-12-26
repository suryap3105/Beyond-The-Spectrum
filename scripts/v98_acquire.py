"""Coordinate-vetted BTS enrollment and public archival ZTF photometry with retryable batches."""
import argparse
import gzip
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord

from v96_census import aliases, sexagesimal, family
from v97_ztf_bulk import batch
from v97_ztf_data import BTS_URL
from v98_protocol import CACHE, CL, OLD, PROTOCOL, ROOT, csv, jsonfile, sha


def catalog(start, end, labelled=False):
    params = dict(f="s", format="csv", startpeakdate=start, endpeakdate=end, subsample="sn")
    response = requests.get(BTS_URL, params=params, timeout=90)
    response.raise_for_status()
    cols = ["ZTFID","IAUID","RA","Dec","redshift","peakt"] + (["type"] if labelled else [])
    return pd.read_csv(io.BytesIO(response.content), usecols=cols).rename(columns={"ZTFID":"object_id"})


def vet(h, prior):
    from v8_inputs import coordinates
    h = h.copy()
    history = set().union(*(aliases(a) for a in prior.aliases))
    coords = coordinates(h)
    _, distance, _ = coords.match_to_catalog_sky(coordinates(prior.dropna(subset=["ra","dec"])))
    if len(h) > 1:
        _, peer, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
        peer = peer.arcsec
    else:
        peer = np.full(len(h),np.inf)
    h["history_arcsec"], h["peer_arcsec"] = distance.arcsec, peer
    h["reason"] = ""
    h.loc[[bool(aliases(i,j)&history) for i,j in zip(h.object_id,h.IAUID)],"reason"] = "alias overlap"
    h.loc[(distance.arcsec<=3)|(peer<=3)|h.parent.duplicated(False),"reason"] = "coordinate or peer overlap"
    return h


def roster():
    from v8_inputs import coordinates,dust
    if (ROOT/"lineage/enrollment_seal.json").exists():
        for p,hsh in json.loads((ROOT/"lineage/enrollment_seal.json").read_text()).items():
            if sha(p)!=hsh: raise ValueError("Changed enrollment")
        return
    prior = pd.read_csv("results/phase_v96/identity_records.csv.gz",usecols=["ra","dec","aliases"])
    older = pd.read_csv(OLD/"roster.csv")
    older["aliases"] = older[["object_id","parent","IAUID"]].fillna("").agg("|".join,axis=1)
    prior = pd.concat([prior,older[prior.columns]])
    paths = []
    for name, dates, known in [("future",PROTOCOL["future"],False),("expansion",["2024-04-01","2024-12-31"],True)]:
        h = catalog(*dates,labelled=known)
        h["ra"] = h.RA.map(lambda s: 15*sexagesimal(s))
        h["dec"] = h.Dec.map(sexagesimal)
        h["parent"] = [next(iter(aliases(j)),i.lower()) for i,j in zip(h.object_id,h.IAUID)]
        if h[["ra","dec"]].isna().any().any():raise ValueError("Unresolved BTS coordinates")
        h = vet(h,prior)
        pat = r"ZTF(25|26)[a-z]{7}" if name=="future" else r"ZTF24[a-z]{7}"
        h.loc[~h.object_id.str.fullmatch(pat,na=False),"reason"] = "discovery outside window"
        if known:
            h["truth"] = h["type"].map(family)
            h.loc[~h.truth.eq("Ibc")&h.reason.eq(""),"reason"] = "outside Ibc training expansion"
        h["redshift"] = pd.to_numeric(h.redshift,errors="coerce")
        h["MWEBV"] = dust(coordinates(h))
        h["aliases"] = h.object_id+"|"+h.IAUID.fillna("")
        csv(h,"lineage/"+name+".csv")
        paths.append(ROOT/"lineage"/(name+".csv"))
        prior = pd.concat([prior,h[prior.columns]])
        print(name,len(h),int(h.reason.eq("").sum()),flush=True)
    jsonfile(ROOT/"lineage/enrollment_seal.json",{str(p):sha(p) for p in paths},immutable=True)


def groups(ids,n):
    return [ids[i:i+n] for i in range(0,len(ids),n)]


def fetch_alerts():
    path = CACHE/"alerts"
    path.mkdir(parents=True,exist_ok=True)
    enroll = [pd.read_csv(ROOT/"lineage"/(s+".csv")).query("reason.isna()",engine="python").object_id for s in ("future","expansion")]
    photo = pd.read_csv(OLD/"published_photometric_roster.csv",usecols=["NAME"]).NAME
    ids = list(dict.fromkeys([*enroll[0],*enroll[1],*photo]))
    jobs = groups([i for i in ids if not (path/(i+".json.gz")).exists()],40)
    def get(part):
        for oid, rows in batch(part).items():
            dest = path/(oid+".json.gz")
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(rows,allow_nan=False).encode(),mtime=0))
            tmp.replace(dest)
    with ThreadPoolExecutor(3) as ex:
        for i,_ in enumerate(ex.map(get,jobs)):
            if i%20==0:print("alert batches",i+1,"/",len(jobs),flush=True)


def tap(part):
    if not all(re.fullmatch(r"ZTF[0-9]{2}[a-z]{7}",s) for s in part):raise ValueError("Invalid ZTF ID")
    query = "SELECT * FROM ztf.forced_photometry WHERE oid IN ("+",".join("'"+s+"'" for s in part)+") AND fid IN (1,2)"
    url = "https://tap.alerce.online/tap/sync"
    for attempt in range(4):
        try:
            response = requests.get(url,params=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=200000,QUERY=query),timeout=(15,100))
            response.raise_for_status()
            frame = pd.read_csv(io.BytesIO(response.content))
            if "oid" not in frame or len(frame)>=200000 or not set(frame.oid)<=set(part):
                raise ValueError("Truncated or invalid TAP table")
            return frame
        except (requests.RequestException,ValueError):
            if attempt==3:raise
            time.sleep(2**attempt)


def fetch_forced():
    dest = CACHE/"forced"
    dest.mkdir(parents=True,exist_ok=True)
    hist = pd.read_csv(OLD/"manifest.csv").query("sample!='temporal'").object_id
    new = [pd.read_csv(ROOT/"lineage"/(name+".csv")).query("reason.isna()",engine="python").object_id for name in ["expansion","future"]]
    ids = sorted(set(hist).union(*new))
    def get(part):
        import hashlib
        p = dest/(hashlib.sha256(",".join(part).encode()).hexdigest()[:16]+".csv.gz")
        if not p.exists():
            frame = tap(part)
            tmp = p.with_suffix(".partial")
            frame.to_csv(tmp,index=False,compression={"method":"gzip","mtime":0})
            tmp.replace(p)
        return dict(path=str(p),query_ids="|".join(part),sha256=sha(p))
    with ThreadPoolExecutor(3) as ex:
        records=[]
        for i,row in enumerate(ex.map(get,groups(ids,80))):
            records.append(row)
            if i%12==0:print("TAP batches",i+1,flush=True)
    csv(pd.DataFrame(records),"acquisition/forced_requests.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["roster","alerts","forced"],nargs="+")
    for stage in parser.parse_args().stage:
        {"roster":roster,"alerts":fetch_alerts,"forced":fetch_forced}[stage]()
