"""Retrieve historical boundary examples, signed public visits, and an unlabelled later roster."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from v96_census import aliases,sexagesimal
from v8_fetch import family
from v8_inputs import coordinates,dust
from v97_ztf_bulk import batch
from v98_acquire import catalog,tap,vet,groups
from v99_protocol import ROOT,CACHE,V98,CACHE98,csv

def reference():
    h=pd.read_csv(V98/"lineage/parents.csv")
    q=pd.read_csv("results/phase_v97/ztf/manifest.csv").query("sample=='temporal'")
    h=pd.concat([h,q],ignore_index=True)
    h["aliases"]=h.object_id+"|"+h.parent.fillna("")
    old=pd.read_csv("results/phase_v96/identity_records.csv.gz")
    old=old[old.role.fillna("").str.contains("eval|reserve|control|template",case=False)]
    return pd.concat([h,old],ignore_index=True)[["ra","dec","aliases"]].dropna()

def setup(h):
    h=h[h.object_id.str.fullmatch(r"ZTF[0-9]{2}[a-z]{7}",na=False)].copy()
    h["ra"]=h.RA.map(lambda x:15*sexagesimal(x));h["dec"]=h.Dec.map(sexagesimal)
    h["parent"]=[next(iter(aliases(j)),i.lower()) for i,j in zip(h.object_id,h.IAUID)]
    h["redshift"]=pd.to_numeric(h.redshift,errors="coerce")
    h["epoch"]=pd.to_numeric(h.peakt,errors="coerce")+57999.5
    h["MWEBV"]=dust(coordinates(h)) if len(h) else np.nan
    return h

def history():
    path=ROOT/"acquisition/historical.csv"
    if path.exists():return pd.read_csv(path)
    b=pd.read_csv("data/phase_v8/bts_until_2023.csv").rename(columns={"ZTFID":"object_id"})
    late=pd.read_csv(V98/"lineage/expansion.csv")
    h=setup(pd.concat([b,late],ignore_index=True).drop_duplicates("object_id"))
    h=vet(h,reference())
    h["truth"]=h.type.fillna("").map(family)
    h["subtype"]=h.type
    keep=h[h.reason.eq("")].copy()
    hard=keep[keep.type.isin(["SN IIb","SN Ib","SN Ic","SN Ic-BL","SN Ibn","SN Ib-pec","SN Ia-91bg","SN Ia-pec","SN Iax"])]
    ids=set(hard.object_id)
    for subtype in ["SN Ia","SN II"]:
        pool=keep[keep.type.eq(subtype)].set_index("object_id")
        for row in hard[hard.truth.eq("Ibc")].sort_values("object_id").itertuples():
            if pool.empty:break
            dist=((pool.redshift-row.redshift)/.04).fillna(2)**2+((pool.epoch-row.epoch)/365)**2
            if np.isfinite(row.peakmag):dist+=((pool.peakmag-row.peakmag)/1.5).fillna(1)**2
            matched=dist.idxmin();ids.add(matched);pool=pool.drop(matched)
    out=keep[keep.object_id.isin(ids)].copy();out["sample"]="acquired"
    csv(h[["object_id","parent","reason","history_arcsec","peer_arcsec","type"]],"acquisition/historical_screen.csv")
    csv(out,path.relative_to(ROOT));return out

def fresh(asof):
    dest=ROOT/f"prospective/{asof}/roster.csv"
    if dest.exists():return pd.read_csv(dest)
    end=min(date.fromisoformat(asof)-timedelta(days=2),date(2027,11,30))
    h=setup(catalog("2026-12-01",end.isoformat(),labelled=False))
    prior=reference()
    extra=history().copy();extra["aliases"]=extra.object_id+"|"+extra.parent
    prior=pd.concat([prior,extra[prior.columns]])
    if len(h):h=vet(h,prior)
    else:h["reason"]=""
    csv(h,dest.relative_to(ROOT))
    return h

def fetch(h):
    alerts=CACHE/"alerts";alerts.mkdir(exist_ok=True,parents=True)
    missing=[i for i in h.object_id if not (alerts/(i+".json.gz")).exists() and not (CACHE98/"alerts"/(i+".json.gz")).exists()]
    def get(part):
        for k,rows in batch(part).items():
            p=alerts/(k+".json.gz");tmp=p.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(rows,allow_nan=False).encode(),mtime=0));tmp.replace(p)
    with ThreadPoolExecutor(3) as pool:list(pool.map(get,groups(missing,35)))

def forced(h,extra):
    dest=CACHE/"tap";dest.mkdir(parents=True,exist_ok=True)
    ids=sorted(set(h.object_id)|set(extra))
    def get(part):
        name=hashlib.sha256(",".join(part).encode()).hexdigest()[:20]
        p=dest/(name+".csv.gz")
        if not p.exists():
            t=tap(part);tmp=p.with_suffix(".tmp");t.to_csv(tmp,index=False,compression={"method":"gzip","mtime":0});tmp.replace(p)
        return dict(file=str(p),requested="|".join(part))
    with ThreadPoolExecutor(3) as pool:return list(pool.map(get,groups(ids,65)))

def run(asof):
    h=history();n=fresh(asof);n=n[n.reason.fillna("").eq("")]
    allrows=pd.concat([h,n],ignore_index=True)
    fetch(allrows)
    cov=pd.read_csv(V98/"acquisition/coverage.csv.gz")
    recover=cov.query("sample=='supplement' and truth=='Ibc' and not C_qualified").object_id
    csv(pd.DataFrame(forced(allrows,recover)),"acquisition/tap_batches.csv")
    print("historical candidates",len(h),"recovery queries",len(recover),"unopened roster",len(n),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--asof",default=date.today().isoformat());run(parser.parse_args().asof)
