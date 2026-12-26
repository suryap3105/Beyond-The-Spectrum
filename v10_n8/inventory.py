"""Prior science inventory, source-level ordinary subtype counts and overlap flags."""
from common8 import *
from reserve7 import norm,sky
from scipy.spatial import cKDTree
import joblib

def run():
    from offsets7 import cols
    from history5 import raw
    hist,_=raw()
    _,full,*_=joblib.load(R/"v10_n/results/observed.joblib")
    later=pd.read_csv(T/"visits.csv.gz",dtype={"pid":str})
    assert not later.duplicated(["oid","pid","band"]).any()
    recent={o:g[["mjd","band","flux","sigma"]].to_numpy() for o,g in later.groupby("oid")}
    all_curves={**full,**hist,**recent}
    x=features()
    roles=read(V/"roles.csv")
    ref=pd.read_csv(R/"v101s/results/joint_parents.csv").set_index("object_id")
    host=read(R/"v10_nplus/results/host_context.csv").galaxy
    roles=roles.join(ref[["ra","dec"]])
    roles["host"]=host
    roles["cohort"]=np.where(roles.quality,"dense_","sparse_")+roles.role.astype(str)
    old=read(Q/"sensitivity/panel.csv")
    old["cohort"]=np.where(old.index.isin(read(Q/"panel.csv").index),"chronological","type_selected_additions")
    late=read(T/"outcomes.csv")
    late["cohort"]=np.where(late.full90,"later_complete","later_censored")
    z=pd.concat([roles,old,late])
    assert z.index.is_unique and z.parent.is_unique
    records=[]
    for oid,r in z.iterrows():
        d=all_curves[oid]
        assert np.isfinite(d).all() and np.all(d[:,3]>0) and np.isin(d[:,1],[0,1]).all()
        assert np.all(np.diff(d[:,0])>=0)
        records.append(dict(oid=oid,n=len(d),first=d[0,0],last=d[-1,0],g=sum(d[:,1]==0),r=sum(d[:,1]==1),
             duplicate_rows=len(d)-len(np.unique(d,axis=0)),input_array_sha256=hashlib.sha256(np.asarray(d,dtype="<f8").tobytes()).hexdigest(),
             exposure_provenance="PID retained" if oid in recent else "PID in broker files" if oid in hist else "historical array"))
    v=pd.DataFrame(records).set_index("oid")
    z=z.drop(columns="n",errors="ignore").join(v)
    z["trigger_offset"]=z["first"]-z.trigger
    z["past90"]=z["last"]>z.trigger+90.00001
    assert (z.loc[x.index,"n"]==x.n).all()
    z["survey"]="ZTF"
    z["eligible"]=False
    z["known_host_repeat"]=z.host.notna()&z.host.duplicated(False)
    z["nearest_arcsec"]=cKDTree(sky(z)).query(sky(z),2)[0][:,1]*206265
    z["sky_flag"]=z.nearest_arcsec.le(3)
    keep="parent survey cohort truth branch trigger full90 host host_known shared_host close n g r first last trigger_offset past90 duplicate_rows exposure_provenance input_array_sha256 known_host_repeat nearest_arcsec sky_flag eligible".split()
    csv(OUT/"prior_ztf_provenance.csv.gz",z[keep].reset_index())
    summary=[]
    def add(name,d,note="historical"):
        assert d.index.is_unique
        counts=d.branch.value_counts()
        summary.append(dict(cohort=name,records=len(d),known_Ibc=sum(d.truth=="Ibc"),Ib=counts.get("Ib",0),Ic=counts.get("Ic",0),
            Ic_BL=counts.get("Ic_BL",0),Ibn=counts.get("Ibn",0),other_Ibc=sum(d.truth.eq("Ibc")&~d.branch.isin(BRANCHES[:4])),
            missing_family=int((~d.truth.isin(["Ia","II","Ibc"])).sum()),qualification=0,reason=note))
    for name,d in z.groupby("cohort"):add(name,d)
    add("enriched_overlapping",old,note="includes chronological")
    other=read(Y/"validation_parents.csv")
    for key,g in other.groupby("domain"):add("previous_"+key,g,note="previous validation only")
    yse=read(V/"yse.csv")
    yse["branch"]=yse.subtype.map({"SN Ib":"Ib","SN Ic":"Ic","SN Ic-BL":"Ic_BL","SN Ibn":"Ibn"})
    add("YSE_frame",yse)
    subset=pd.read_csv(S/"band_parents.csv")
    add("YSE_matched",yse.loc[subset.parent],note="subset of YSE frame")
    des=read(A/"des_registry.csv")
    add("DES_registry",des)
    dv=pd.read_csv(A/"des_visits.csv.gz",usecols=["oid","mjd","band","sigma"])
    assert set(dv.oid)==set(des.index[des.eligible]) and dv.sigma.gt(0).all()
    for tag,data in des.groupby("pool"):add("DES_"+tag,data,note="subset of DES registry")
    yph=pd.read_csv(V/"yse_phot.csv.gz")
    assert set(yph.parent)<=set(yse.index) and yph.sigma.gt(0).all() and not yph.duplicated().any()
    rows=[]
    for src,d,vis in [("YSE",yse,yph.rename(columns={"parent":"oid"})),("DES",des,dv),("old",other,None)]:
        ledger=d[["branch","truth","ra","dec"]].copy()
        ledger["source"]=src
        ledger["host"]=d.host.astype("string") if "host" in d else pd.Series(pd.NA,index=d.index,dtype="string")
        ledger["alias"]=d.alias if "alias" in d else ""
        ledger["cross_source_alias"]=ledger.alias.map(norm).isin(set(z.index.map(norm))|set(z.parent.map(norm)))
        if vis is not None:
            g=vis.groupby("oid")
            ledger["n"]=g.size()
            ledger["start"]=g.mjd.min()
            ledger["end"]=g.mjd.max()
            ledger["bands"]=g.band.agg(lambda a:"".join(sorted(set(a))))
        else:ledger["n"]=d.n
        ledger["previous_name"]=ledger.index.map(norm).isin(set(z.index.map(norm))|set(z.parent.map(norm)))
        ledger["ZTF_sep_arcsec"]=np.nan
        mask=ledger.ra.notna()&ledger.dec.notna()
        ledger.loc[mask,"ZTF_sep_arcsec"]=cKDTree(sky(z)).query(sky(ledger[mask]))[0]*206265
        ledger["previous_sky"]=ledger.ZTF_sep_arcsec.le(3)
        ledger["qualification"]=False
        rows.append(ledger.reset_index())
    csv(OUT/"prior_survey_provenance.csv.gz",pd.concat(rows,ignore_index=True))
    src=pd.read_csv(R/"v10/inputs/identity_records.csv.gz",usecols=["source","parent","subtype"],low_memory=False)
    src["key"]=src.parent.map(norm)
    src["branch"]=src.subtype.fillna("").str.replace(r"^(?:SN|AT)\s*","",regex=True).str.strip()
    archive=[]
    for key,g in src.groupby("source"):
        ib=set(g.loc[g.branch.eq("Ib"),"key"])-{""}
        ic=set(g.loc[g.branch.eq("Ic"),"key"])-{""}
        archive.append(dict(source=key,records=len(g),normalized_parents=g.key.nunique(),Ib=len(ib-ic),Ic=len(ic-ib),
                            conflicting=len(ib&ic),missing_subtype=int(g.subtype.isna().sum()),qualification=0))
    csv(OUT/"identity_source_coverage.csv",archive)
    df=pd.DataFrame(summary)
    csv(OUT/"historical_coverage.csv",df)
    flags=z.groupby("cohort").agg(parents=("parent","size"),host_present=("host","count"),sky_flags=("sky_flag","sum"),
          shared_known_host=("known_host_repeat","sum"),duplicate_visits=("duplicate_rows","sum"),past90=("past90","sum"))
    csv(OUT/"provenance_flags.csv",flags.reset_index())
    write(OUT/"identity_audit.md","\n".join(["# Historical parent and measurement audit","",
        "The reviewed scoring populations and earlier survey sources are listed separately. Totals across rows are not additive. Blank labels, incomplete histories, previous exclusions and unresolved host assignments remain visible. Every historical parent is ineligible for new qualification.","",
        mdtable(df[["cohort","records","known_Ibc","Ib","Ic","Ic_BL","Ibn","other_Ibc","missing_family"]]),"",
        f"Across {len(z):,} unique ZTF identities the archive contains {int(z.n.sum()):,} visits. Object and canonical parent keys are unique in this combined frame. Every stored N6 visit count was checked against its raw historical array. The original development stream is preserved as an array fingerprint where no per-exposure ID survives. Counts for g and r include the archived epochs before the three-sigma feature mask.",
        "",mdtable(flags.reset_index()),"",
        "Sky flags mark any peer within three arcseconds. Known hosts are from the available sparse host table. Unknown hosts and aliases cannot establish isolation. These flags identify records for exclusion or review and do not silently change frozen evaluation populations.",
        "",f"YSE contributes {len(yph):,} archive exposures and DES contributes {len(dv):,} records across {dv.oid.nunique():,} historically eligible IDs. DES labels are sparse. Earlier validation sets have only summary counts in this inventory. No ordinary subtype is inferred from a broad Ibc label. Source-level coverage separately counts exact Ib and Ic tags in the identity index after normalizing names within source. Conflicts are listed separately. These are catalogue tags, not verified independent spectroscopy.",
        "","[All catalogue sources](identity_source_coverage.csv) · [ZTF provenance](prior_ztf_provenance.csv.gz) · [Survey provenance](prior_survey_provenance.csv.gz)"]))
    print("Historical ZTF parents",len(z),"prior survey entries",sum(len(a) for a in rows))
if __name__=="__main__":run()
