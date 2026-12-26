"""Pre-fit identity audit and partitioned ingestion for PHASE V7."""
import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse_single_table
import sncosmo

OUT = Path("results/phase_v7")
V6 = Path("results/phase_v6")
YSE = Path("data/plasticc/yse_dr1.tar.gz")
CLASSES = ["Ia","II","Ibc"]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(path):
    for f,h in json.loads(Path(path).read_text()).items():
        if digest(f)!=h: raise ValueError("Hash mismatch: "+f)


def seal(path,files):
    obj = {Path(f).as_posix():digest(f) for f in files}
    if path.exists() and json.loads(path.read_text())!=obj: raise ValueError("Conflicting seal "+str(path))
    path.write_text(json.dumps(obj,indent=2))


def headers(text):
    return {k:v.strip() for k,_,v in (l.partition(":") for l in text.splitlines()) if k!="OBS"}


def normalize(name):
    return re.sub(r"[^a-z0-9]","",str(name).lower()).removeprefix("sn").removeprefix("at")


def names(h):
    vals=[h["SNID"],*re.split("[,;/|]",h.get("otherID","")),*re.split("[,;/|]",h.get("IAUC",""))]
    return {normalize(v) for v in vals if v.strip().lower() not in ("","unknown","na","-99","none")}


def sky(df):
    return SkyCoord(df.ra.to_numpy(),df.dec.to_numpy(),unit="deg")


def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    for f in [V6/"model_lock.json",V6/"reference_lock.json",V6/"input_lock.json"]:
        verify(f)
    with ZipFile("outputs/Supernova-PHASE-V6-Mentor-Review.zip") as bundle:
        checks=json.loads(bundle.read("Supernova-Mentor-Review/V6_MANIFEST.json"))
        for f,h in checks.items():
            if f.startswith("results/phase_v6/") and digest(f)!=h: raise ValueError(f)
    roster=pd.read_csv(V6/"yse_screen.csv.gz").query("status=='included'").set_index("object_id")
    # Read catalog headers for identity and label verification only.
    hist=pd.concat([pd.read_csv(p).assign(origin=str(p)) for p in
        [*[Path("runs/peak_transfer")/(s+"_hosts.csv") for s in ("cfa","csp","external","audit")],
         Path("runs/peak_transfer/host_sensitivity/external_hosts.csv"),Path("runs/sparse_ii/external_hosts.csv")]])
    historical_names={normalize(n.split("_")[-1]) for n in hist.object_id}
    historical_names.update(normalize(n) for n in pd.read_csv("data/das2024_peak_truth.csv").source)
    broad=pd.read_csv("results/phase_v5/broad_intake.csv")
    historical_names.update(normalize(n) for n in [*broad.object_id,*broad.alias])
    with ZipFile("data/plasticc/ps1_mds.zip") as z:
        ps=[headers(z.read(k).decode("latin1").split("OBS:")[0]) for k in z.namelist()
            if k.endswith(".snana.dat") and not Path(k).name.startswith(".") and "__MACOSX/" not in k]
    psnames=set.union(*(names(p) for p in ps))
    psky=sky(pd.DataFrame([dict(ra=float(h["RA"].split()[0]),dec=float(h["DECL"].split()[0])) for h in ps]))
    coords=sky(roster)
    _,dh,_=coords.match_to_catalog_sky(sky(hist.dropna(subset=["ra","dec"])))
    _,dp,_=coords.match_to_catalog_sky(psky)
    _,ds,_=coords.match_to_catalog_sky(coords,nthneighbor=2)
    aliases={}; manifest=[]
    with tarfile.open(YSE) as t:
        for oid,r in roster.iterrows():
            with t.extractfile(r.source_member) as f:
                h=headers(f.read().decode().split("OBS:")[0])
            a=names(h)
            if (h["SNID"]!=oid or h["SPEC_CLASS_BROAD"].removeprefix("SN ")!=r.truth or h["SPEC_CLASS"]!=r.subtype
                    or r.role!=("train" if hashlib.sha256(oid.encode()).digest()[0]%2==0 else "evaluation")):
                raise ValueError("Source label or partition mismatch "+oid)
            if a&aliases.keys(): raise ValueError("Repeated physical alias "+oid)
            aliases.update({n:oid for n in a})
            i=roster.index.get_loc(oid)
            if a&(historical_names|psnames) or min(dh.arcsec[i],dp.arcsec[i],ds.arcsec[i])<3: raise ValueError("Possible overlap "+oid)
            manifest.append(dict(object_id=oid,role=r.role,aliases="|".join(sorted(a)),source_member=r.source_member,
                historical_arcsec=dh.arcsec[i],PS1_MDS_arcsec=dp.arcsec[i],nearest_YSE_arcsec=ds.arcsec[i],spectroscopic_label_verified=True))
    ids=pd.DataFrame(manifest).set_index("object_id")
    assert ids.role.value_counts().to_dict()=={"evaluation":218,"train":196}
    ids.to_csv(OUT/"identities.csv")
    roster[roster.role=="train"][["truth","subtype"]].to_csv(OUT/"training_labels.csv")
    ids[ids.role=="evaluation"][["role","source_member"]].to_csv(OUT/"reserved_ids.csv")
    seal(OUT/"partition_lock.json",[OUT/"identities.csv",OUT/"training_labels.csv",OUT/"reserved_ids.csv",
        "PHASE_V7_PROTOCOL.md",YSE,V6/"yse_screen.csv.gz","data/plasticc/ps1_mds.zip",V6/"reference_lock.json",V6/"model_lock.json"])
    print("Verified aliases, archive labels, positions and split",ids.role.value_counts().to_dict(),flush=True)


def response_curves():
    records=[]
    for key in ["mds_g","mds_r","mds_i","mds_z","sloan_r","sloan_i","csp_r","csp_i","B","V"]:
        if key.startswith(("mds","sloan")):
            f=Path("data/rule_templates")/(key+".xml")
            tab=parse_single_table(str(f)).to_table()
            wave,trans=np.array(tab[tab.colnames[0]]),np.array(tab[tab.colnames[1]])
        elif key.startswith("csp"):
            wave,trans=np.loadtxt("data/plasticc/csp/"+key[-1]+".dat",unpack=True)[:2]
        else:
            b=sncosmo.get_bandpass("bessell"+key.lower())
            wave,trans=b.wave,b.trans
        records.extend(dict(profile=key,wavelength=w,transmission=t) for w,t in zip(wave,trans))
    pd.DataFrame(records).to_csv(OUT/"response_curves.csv.gz",index=False)


def read_yse(role):
    verify(OUT/"partition_lock.json")
    ids=pd.read_csv(OUT/"identities.csv").query("role==@role")
    if role=="evaluation": verify(OUT/"model_lock.json")
    hosts=[];visits=[]
    with tarfile.open(YSE) as t:
        for row in ids.itertuples():
            lines=t.extractfile(row.source_member).read().decode()
            h=headers(lines)
            z=h["REDSHIFT_FINAL"].split(); ebv=h["MWEBV"].split()
            pts=[]
            for line in lines.splitlines():
                if not line.startswith("OBS:"): continue
                _,tm,b,_,f,e,_,_,flag=line.split()
                tm,f,e=map(float,(tm,f,e))
                if b in ("g","r","i","z") and int(flag,16)==0 and np.isfinite(tm+f+e) and e>0:
                    pts.append((tm,b,f,e))
            p=pd.DataFrame(pts,columns=["mjd","band","flux","error"])
            # Inverse-variance nightly means protect the anchor from repeated exposures.
            r=p[(p.band=="r")&(p.flux/p.error>=4)]
            if r.empty: raise ValueError("Designated r detection missing: "+row.object_id)
            r=r.assign(night=np.floor(r.mjd)).groupby("night")[["mjd","flux"]].median()
            anchor=r.loc[r.flux.idxmax(),"mjd"]
            p=p[(p.mjd>=anchor-50)&(p.mjd<anchor+180)]
            visits.append(p.assign(object_id=row.object_id))
            hosts.append(dict(object_id=row.object_id,redshift=float(z[0]),zerr=float(z[2]),MWEBV=float(ebv[0]),
                ebverr=float(ebv[2]),epoch=anchor,system="ps1"))
    pd.concat(visits).to_csv(OUT/(role+"_flux.csv.gz"),index=False)
    pd.DataFrame(hosts).to_csv(OUT/(role+"_hosts.csv"),index=False)


if __name__=="__main__":
    import sys
    if sys.argv[1]=="train":
        audit();response_curves()
    read_yse(sys.argv[1])
