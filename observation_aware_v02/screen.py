"""Independent development intake. Match identities before exposing historical types."""
from pathlib import Path
import hashlib, csv, json, re, sys
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
R=D.parent
OLD=R/"observation_aware_v01"
Q=R/"v10_n8_qualification_101"
RAW=D/"public"
STOP=61375
if not __debug__:raise RuntimeError("Require invariant checks")


def sha(p):
    with p.open("rb") as fd:return hashlib.file_digest(fd,"sha256").hexdigest()


def dump(p,data):
    with p.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def save(p,data):
    pd.DataFrame(data).to_csv(p,index=False,mode="x",lineterminator="\n",float_format="%.17g")


def norm(value):
    s=re.sub("[^a-z0-9]","",str(value).lower())
    s=re.sub("^(sn|at)(?=20[0-9]{2}[a-z])","",s)
    return "" if s in {"unknown","null","none","nan","na","unresolved","0"} else s


def names(*items):
    return {norm(x) for item in items for x in re.split("[,;|/]",str(item)) if norm(x)}


def sexa(values,ra=False):
    s=values.str.strip().str.replace(":", " ",regex=False)
    a=s.str.split(expand=True).astype(float).values
    assert a.shape[1]==3 and (a[:,1:]>=0).all() and (a[:,1:]<60).all()
    return np.where(s.str.startswith("-"),-1.,1.)*(np.abs(a[:,0])+a[:,1]/60+a[:,2]/3600)*(15 if ra else 1)


def xyz(ra,dec):
    a,b=np.deg2rad(ra),np.deg2rad(dec)
    return np.c_[np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)]


def dist(d):
    return np.rad2deg(2*np.arcsin(np.minimum(1,d/2)))*3600


def viz(name):
    raw=(RAW/(name+".tsv")).read_text(encoding="utf8").splitlines()
    assert any("J/ApJS/213/19/"+name in a for a in raw if a.startswith("#"))
    header,units,sep,*rows=[x for x in raw if x.strip() and not x.startswith("#")]
    k=header.split("\t")
    t=pd.DataFrame([s.split("\t") for s in rows],columns=k).apply(lambda c:c.str.strip())
    assert t.recno.is_unique and len(t)==(64 if name=="snsample" else 6462)
    return t


def inputs():
    b=pd.read_csv(RAW/"bts_history.csv",dtype=str,keep_default_na=False,
                  usecols=["ZTFID","IAUID","RA","Dec","peakt"])
    t=b.peakt.astype(float)+57999.5
    assert len(b)>10000 and t.between(58119,STOP,inclusive="left").all()
    b=pd.DataFrame(dict(oid=b.ZTFID,alias=b.IAUID,ra=sexa(b.RA,True),dec=sexa(b.Dec),epoch=t,source="BTS"))
    z=viz("snsample")
    a=pd.DataFrame(dict(oid="SN"+z.SN,alias=z.SN,ra=sexa(z.RAJ2000,True),dec=sexa(z.DEJ2000),
                        epoch=(pd.to_datetime(z.Date)-pd.Timestamp("1858-11-17")).dt.days,
                        source="Bianco"))
    out=pd.concat([a,b],ignore_index=True)
    assert out.ra.between(0,360,inclusive="left").all() and out.dec.between(-90,90).all()
    return out


def prior_paths():
    candidates=[R/"v10_n7_baseline/data/training_manifest.csv",
                R/"v10_n7_baseline/predictions/scores.csv",
                R/"v10_n8/results/prior_ztf_provenance.csv.gz",
                Q/"archive/development_exclusions.csv"]
    candidates.extend(R/name for name in json.loads((Q/"evidence/identity_inputs.json").read_text()))
    for s in pd.read_csv(R/"v10_n4/sources/veto.csv").veto:
        candidates.append(R/s.replace("\\","/"))
    candidates.extend([R/"v10_n4/sources/pool.csv",R/"v101_102d_replication/results/draw.csv"])
    return list(dict.fromkeys(candidates))


def load_prior(p):
    keys=["oid","object_id","aliases","alias_list","alias","parent","parent_id","IAUID","iau_name","identity","id","source_event_id"]
    use=keys+["ra","dec","RA","Dec"]
    d=pd.read_csv(p,usecols=lambda c:c in use,dtype=str,keep_default_na=False,low_memory=False)
    assert len(set(d)&set(keys)), p
    if {"ra","dec"}<=set(d):
        ra=pd.to_numeric(d.ra,errors="coerce").values
        dec=pd.to_numeric(d.dec,errors="coerce").values
    elif {"RA","Dec"}<=set(d):
        ra,dec=sexa(d.RA,True),sexa(d.Dec)
    else:
        ra=dec=np.full(len(d),np.nan)
    vals=d[[k for k in keys if k in d]].to_numpy()
    return vals,ra,dec


def screen(d):
    hit=[[] for _ in range(len(d))]
    index={}
    for i,row in enumerate(d.itertuples()):
        for k in names(row.oid,row.alias):index.setdefault(k,[]).append(i)
    points=xyz(d.ra,d.dec)
    # CfA catalog right ascension is published only to integer seconds.
    radius=np.where(d.source.eq("Bianco"),10.,3.)
    separation=cKDTree(points).query(points,k=2)[0][:,1]
    peers=dist(separation)<=radius
    for items in index.values():
        if len(items)>1:peers[items]=True
    stats=[]; registry={}
    for p in prior_paths():
        tag=p.relative_to(R).as_posix()
        registry[tag]=sha(p)
        vals,ra,dec=load_prior(p)
        match=set()
        for row in vals:
            for key in names(*row):
                match.update(index.get(key,()))
        good=(ra>=0)&(ra<360)&(abs(dec)<=90)
        positions={}
        if good.any():
            arc=dist(cKDTree(xyz(ra[good],dec[good])).query(points)[0])
            positions={i:arc[i] for i in np.flatnonzero(arc<=radius)}
        first=0
        for i in sorted(match|set(positions)):
            first+=int(not hit[i])
            hit[i].append((tag,i in match,positions.get(i)))
        stats.append(dict(source=tag,records=len(vals),usable_positions=int(good.sum()),id_hits=len(match),
                          positional_hits=len(positions),first_veto=first))
    d["peer_review"]=peers
    d["prior_sources"]=[len(row) for row in hit]
    d["first_veto"]=[row[0][0] if row else "" for row in hit]
    d["id_match"]=[any(r[1] for r in row) for row in hit]
    d["closest_match_arcsec"]=[min((r[2] for r in row if r[2] is not None),default=np.nan) for row in hit]
    d["status"]=np.select([d.id_match,d.prior_sources.gt(0),d.peer_review],
                          ["prior_id","prior_position_review","peer_review"],default="screen_clear")
    edges=[dict(oid=d.oid[i],registry=src,id_match=n,arcsec=a) for i,row in enumerate(hit) for src,n,a in row]
    return d,stats,edges,registry


def taxonomy(s):
    if s in ["Ib","Ic","IIb","Ibn","Ic-BL","Iax","Ia","II","IIn","IIP","Ib/c"]:return s
    if s.startswith("Ia-"):return "peculiar_Ia"
    if s in ["Ib-pec","Ic-pec","Ib-n","Icn","Ib (Ca rich)","Ib-n/IIb-n","Ic/Ic-BL"]:return "review_SE"
    return "other"


def annotate(d):
    z=viz("snsample")
    b=pd.read_csv(RAW/"bts_history.csv",dtype=str,keep_default_na=False,usecols=["ZTFID","type","peakmag"])
    assert list(d.oid)==list("SN"+z.SN)+list(b.ZTFID)
    d["source_type"]=list(z.Type)+list(b.type.str.replace("^SN ","",regex=True))
    d["subtype"]=d.source_type.map(taxonomy)
    d["spectral_reference"]=list(z.r_Sp)+[""]*len(b)
    d["peak_mag"]=np.r_[np.full(len(z),np.nan),pd.to_numeric(b.peakmag,errors="coerce")]
    d["qualification_eligible"]=False
    d["training_approved"]=False
    return d


def run(out):
    d,inventory,edges,refs=screen(inputs())
    assert len(d)==20779
    t=pd.read_csv(R/"v10_n7_baseline/data/training_manifest.csv",usecols=["oid","parent","quality"])
    assert t.parent.is_unique and (~t.quality).sum()==1493
    assert len(pd.read_csv(Q/"archive/development_exclusions.csv"))==753
    out.mkdir()
    save(out/"identities.csv",d)
    save(out/"registry.csv",inventory)
    save(out/"matches.csv.gz",edges)
    dump(out/"registry_hashes.json",refs)
    dump(out/"identity_lock.json", {p.name:sha(p) for p in out.iterdir()})
    d=annotate(d)
    save(out/"screen.csv",d)
    stats=d.groupby(["source","subtype","status"]).size().rename("parents").reset_index()
    save(out/"counts.csv",stats)
    save(out/"exclusions.csv",d.assign(parent=d.oid,aliases=d.alias,host_id="unresolved")
         [["oid","parent","aliases","host_id","ra","dec"]])
    print(pd.crosstab([d.source,d.subtype],d.status).to_string())
    print("Unmatched ordinary",len(d[d.status.eq("screen_clear")&d.subtype.isin(["Ib","Ic"])]))


if __name__=="__main__":
    run(Path(sys.argv[1]))
