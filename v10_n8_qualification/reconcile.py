"""Pre-enrollment identity reconciliation using archived metadata only."""
from frozen import *
from common8 import Q,T,V,A,Y
from reserve7 import norm,tokens,sky,ID
from scipy.spatial import cKDTree
import re

SOURCES={
    "catalogues":ROOT/"v10/inputs/identity_records.csv.gz",
    "training":ROOT/"v101s/results/joint_parents.csv",
    "all_previous_ZTF":RES/"prior_ztf_provenance.csv.gz",
    "historical_and_selected":Q/"sensitivity/panel.csv",
    "later_screen":T/"screen.csv",
    "YSE":V/"yse.csv",
    "host":ROOT/"v10_nplus/results/host_context.csv",
    "earlier_validation":Y/"validation_parents.csv",
    "DES":A/"des_registry.csv"}
def archive():
    data=[]
    for source,path in SOURCES.items():
        df=pd.read_csv(path,usecols=lambda k:k in ID.split()+["object_id","parent_id","galaxy","host","alias"],
                       dtype=str,keep_default_na=False,low_memory=False)
        df=df.rename(columns=dict(object_id="oid",parent_id="parent",galaxy="host_id",host="host_id",alias="aliases"))
        assert df.columns.is_unique
        df=df.reindex(columns=ID.split(),fill_value="")
        # Do not coerce long integer host identifiers to floats.
        for key in ["ra","dec"]:df[key]=pd.to_numeric(df[key],errors="coerce")
        df["source"]=source
        data.append(df)
    return pd.concat(data,ignore_index=True)
def identity_keys(row):
    return tokens(row)|{norm(v) for v in [getattr(row,"source_event_id","")] if norm(v)}
BAD={"","0","unknown","na","nan","none","null","unresolved","pending","missing"}
def reconcile(current,prior):
    insist(len(current)>0 and current.source_event_id.is_unique and current.oid.is_unique and current.parent.is_unique,
           "Duplicate parent, object or discovery identifier")
    insist(current.ra.between(0,360,inclusive="left").all() and current.dec.between(-90,90).all() and
           current.ebv.between(0,1).all(),"Missing or invalid sky position or foreground extinction")
    known=set()
    for row in prior.itertuples():known.update(identity_keys(row))
    hosts={norm(v) for v in prior.host_id}|BAD
    for row in current.itertuples():
        vals=identity_keys(row)
        insist(all(norm(v) not in BAD for v in [row.oid,row.parent,row.source_event_id]),"Invalid identifier")
        insist(not vals&known,"Prior or peer ID, alias or discovery match")
        insist(norm(row.host_id) not in hosts,"Host unresolved or previously used")
        hosts.add(norm(row.host_id));known.update(vals)
    old=prior[prior.ra.between(0,360,inclusive="left")&prior.dec.between(-90,90)]
    insist(len(old)>0,"No prior sky reference")
    xyz=sky(current[["ra","dec"]].astype(float))
    dist=cKDTree(sky(old[["ra","dec"]].astype(float))).query(xyz)[0]
    peer=cKDTree(xyz).query(xyz,k=2)[0][:,1]
    limit=2*np.sin(np.deg2rad(3/3600)/2)
    insist((np.minimum(dist,peer)>limit+1e-14).all(),"Sky match within three arcseconds")
def report(folder):
    d=archive()
    entries=[]
    for source,g in d.groupby("source"):
        names=set()
        for r in g.itertuples():names.update(identity_keys(r))
        entries.append(dict(source=source,records=len(g),identity_keys=len(names),nonempty_host_keys=len(set(g.host_id.map(norm))-BAD),
                      usable_sky=sum(g.ra.between(0,360,inclusive="left")&g.dec.between(-90,90)),eligible=0))
    selected=pd.read_csv(RES/"prior_ztf_provenance.csv.gz",usecols=["parent","oid","cohort"],dtype=str)
    chosen=selected[selected.cohort=="type_selected_additions"]
    supplemental=d[d.source.eq("historical_and_selected")]
    assert len(chosen)==41 and set(chosen.oid)<=set(supplemental.oid)
    csv(folder/"identity_sources.csv",entries)
    dump(folder/"identity_inputs.json",digests(SOURCES.values()))
    print("Reconciled",len(d),"historical source rows, including all 41 selected cases. No qualification credit.")
