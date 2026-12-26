"""Acquire an independent, case-enriched native ZTF development sample from historical BTS."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from v96_census import BTS, OUT, RAW, ZIP, family, sexagesimal
from v96_photometry import extract_hosts

URL = "https://api.alerce.online/ztf/v1/objects/{}/detections"


def roster():
    records = pd.read_csv(OUT/"identity_records.csv.gz").query("source=='BTS'")
    parents = pd.read_csv(OUT/"parents.csv.gz")
    d = records[["object_id","parent"]].merge(parents,on="parent").merge(
        pd.read_csv(BTS),left_on="object_id",right_on="ZTFID",validate="one_to_one")
    z = pd.to_numeric(d.redshift,errors="coerce")
    d = d[d.new_training_candidate & ~d.releases.str.contains("ATLAS100|YSE|MDS") &
          d.type.map(lambda s:family(str(s))).eq(d.family) & z.between(.001,.3)].copy()
    d["redshift"] = z[d.index]
    d["duration_days"] = pd.to_numeric(d.duration,errors="coerce")
    d["peak_abs_mag"] = pd.to_numeric(d.peakabs,errors="coerce")
    d = d.dropna(subset=["duration_days","peak_abs_mag"]).set_index("object_id")
    d["order"] = [hashlib.sha256(("v96-bts-"+k).encode()).hexdigest() for k in d.index]
    d = d.sort_values("order")
    compare = ["redshift","peak_abs_mag","duration_days"]
    scale = np.array([.03,1.,20.])
    matches = []
    used = set()
    for oid,r in d[d.family.eq("Ibc")].iterrows():
        match = [oid]
        for fam in ("Ia","II"):
            pool = d[d.family.eq(fam)&~d.index.isin(used)]
            if pool.empty:
                break
            distance = (((pool[compare]-r[compare].astype(float))/scale)**2).sum(axis=1)
            match.append(distance.idxmin())
        if len(match)==3:
            used.update(match)
            matches.extend(d.loc[match].assign(matched_ibc=oid).to_dict("index").items())
    out = pd.DataFrame(dict(matches)).T
    out.index.name="object_id"
    if not out.parent.is_unique:
        raise ValueError("Duplicate matched parent")
    return out


def fetch(oid):
    path = RAW/"ztf"/(oid+".json.gz")
    url = URL.format(oid)
    if not path.exists():
        for attempt in range(3):
            try:
                r = requests.get(url,timeout=(8,30))
                r.raise_for_status()
                rows = r.json()
                if not isinstance(rows,list):
                    raise ValueError("Unexpected ALeRCE response")
                blob = gzip.compress(r.content,mtime=0)
                stage = path.with_suffix(".part")
                stage.write_bytes(blob)
                stage.replace(path)
                break
            except (requests.RequestException, ValueError) as error:
                if attempt==2 or (getattr(error,"response",None) is not None and error.response.status_code==404):
                    return dict(object_id=oid,url=url,status=str(error)[:200])
    blob = path.read_bytes()
    return dict(object_id=oid,url=url,status="retrieved",sha256=hashlib.sha256(blob).hexdigest())


def prepare(targets):
    hosts,visits = [],[]
    for oid,h in targets.iterrows():
        path = RAW/"ztf"/(oid+".json.gz")
        if not path.exists():
            continue
        rows = []
        for r in json.loads(gzip.decompress(path.read_bytes())):
            if r.get("fid") not in (1,2,3) or not r.get("sigmapsf") or r["sigmapsf"]<=0:
                continue
            if r.get("rb") is not None and r["rb"]<.55:
                continue
            sign = str(r.get("isdiffpos")).lower()
            if sign not in ("1","0","t","f","true","false","-1"):
                continue
            flux = 10**(.4*(27.5-r["magpsf"]))
            rows.append((r["mjd"],"gri"[r["fid"]-1],flux if sign in ("t","true","1") else -flux,
                         flux*.4*np.log(10)*r["sigmapsf"],r["ra"],r["dec"]))
        p = pd.DataFrame(rows,columns=["mjd","band","flux","error","ra","dec"]).dropna().drop_duplicates()
        if p.empty:
            continue
        ra,dec = 15*sexagesimal(h.RA),sexagesimal(h.Dec)
        dra = ((p.ra-ra+180)%360-180)*np.cos(np.radians(dec))
        p = p[np.hypot(dra,p.dec-dec)*3600 <= 3]
        red = p[p.band.eq("r") & p.flux.ge(4*p.error)]
        if red.empty:
            continue
        anchor = red.loc[red.flux.idxmax(),"mjd"]
        p = p[p.mjd.between(anchor-50,anchor+180,inclusive="left")]
        if p.mjd.map(np.floor).nunique()<2:
            continue
        hosts.append(dict(object_id=oid,parent=h.parent,truth=h.family,subtype=h.type,redshift=h.redshift,
                          zerr=.001,MWEBV=np.nan,survey="ZTF",matched_ibc=h.matched_ibc))
        visits.append(p.assign(object_id=oid))
    if not hosts:
        raise ValueError("No matched BTS parents have usable native measurements")
    h = pd.DataFrame(hosts).set_index("object_id")
    p = pd.concat(visits,ignore_index=True)
    h.to_csv(OUT/"bts_new_hosts.csv")
    p.to_csv(OUT/"bts_new_visits.csv.gz",index=False,compression=ZIP)
    extract_hosts(h,p,"ZTF").to_csv(OUT/"bts_new_evidence.csv.gz",index=False,compression=ZIP)
    print(h.truth.value_counts().to_dict(),len(p),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["roster","fetch","prepare"])
    a=parser.parse_args()
    if a.stage=="roster":
        targets=roster()
        targets.to_csv(OUT/"bts_matched_roster.csv")
        print(targets.family.value_counts().to_string())
    else:
        targets=pd.read_csv(OUT/"bts_matched_roster.csv",index_col="object_id")
        if a.stage=="fetch":
            (RAW/"ztf").mkdir(exist_ok=True)
            with ThreadPoolExecutor(4) as pool:
                logs=pd.DataFrame(pool.map(fetch,targets.index))
            logs.to_csv(OUT/"bts_requests.csv",index=False)
            print(logs.status.value_counts().head())
        else:
            prepare(targets)
