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


def development_exclusions():
    extra=pd.read_csv(HERE/"archive/development_exclusions.csv",dtype=str,keep_default_na=False)
    extra["source"]="public_pilot_screen"
    for k in ["ra","dec"]:
        extra[k]=pd.to_numeric(extra[k],errors="raise")
    return extra
def identity_keys(row):
    return tokens(row)|{norm(v) for v in [getattr(row,"source_event_id","")] if norm(v)}
BAD={"","0","unknown","na","nan","none","null","unresolved","pending","missing"}
def host_key(host, parent):
    return "single:"+str(parent) if norm(host) in BAD else "host:"+norm(host)


def reconcile(current,prior,reviews=None):
    insist(len(current)>0 and current.source_event_id.is_unique and current.oid.is_unique and current.parent.is_unique,
           "Duplicate parent, object or discovery identifier")
    insist(current.ra.between(0,360,inclusive="left").all() and current.dec.between(-90,90).all() and
           current.ebv.between(0,1).all(),"Missing or invalid sky position or foreground extinction")
    known=set()
    for row in prior.itertuples():known.update(identity_keys(row))
    prior = prior.reset_index(drop=True)
    for row in current.itertuples():
        vals=identity_keys(row)
        insist(all(norm(v) not in BAD for v in [row.oid,row.parent,row.source_event_id]),"Invalid identifier")
        insist(not vals&known,"Prior or peer ID, alias or discovery match")
        known.update(vals)
    old=prior[prior.ra.between(0,360,inclusive="left")&prior.dec.between(-90,90)]
    insist(len(old)>0,"No prior sky reference")
    xyz=sky(current[["ra","dec"]].astype(float))
    limit=2*np.sin(np.deg2rad(3/3600)/2)+1.e-14
    matches=cKDTree(sky(old[["ra","dec"]].astype(float))).query_ball_point(xyz,limit)
    cases={}
    for i, ids in enumerate(matches):
        for j in ids:
            r=old.iloc[j]
            ref=r.oid or r.parent or "archive-"+str(r.name)
            cases[current.oid.iloc[i],ref]=None
    for i,j in cKDTree(xyz).query_pairs(limit):
        cases[current.oid.iloc[j],current.oid.iloc[i]]=current.trigger.iloc[i]
    decisions={} if reviews is None else {(r.oid,r.match_id):r for r in reviews.itertuples()}
    insist(set(cases)==set(decisions) and len(decisions)==(0 if reviews is None else len(reviews)),
           "Sky match needs one independent positional and temporal decision per pair")
    for pair,time in cases.items():
        review=decisions[pair]
        ref=float(review.reference_mjd)
        t=float(current.loc[current.oid==pair[0],"trigger"].iloc[0])
        insist(np.isfinite(ref) and ref>0 and ref<=current.trigger.max() and
               (time is None or abs(ref-time)<1e-6),"Inconsistent comparison epoch")
        expected="distinct_deblended" if abs(t-ref)<=90 else "distinct_epochs"
        insist(review.ruling==expected and norm(review.evidence_id) not in BAD,"Unresolved or duplicate transient")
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
