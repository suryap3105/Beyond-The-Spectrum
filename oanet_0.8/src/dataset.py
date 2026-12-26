"""Selection census, prior use and parent-level dataset. Never computes model scores."""
from fetch import *
from phase1 import load
from metrics import prop

def angle(s,ra=False):
    parts=s.str.strip().str.lstrip("+-").str.split(":",expand=True).astype(float)
    a=parts[0]+parts[1]/60+parts[2]/3600
    return a*np.where(s.str.startswith("-"),-1,1)*(15 if ra else 1)
def cuts():
    b=pd.read_parquet(PROC/"bts.parquet")
    b=b[b.candidate].copy()
    summary=[]
    b["reason"]="pass"
    def gate(k,ok):
        current=b.reason.eq("pass")
        keep=ok.fillna(False)
        for name,sub in b.groupby("family"):
            mask=b.family.eq(name)&current
            summary.append(dict(step=k,family=name,entered=mask.sum(),removed=(mask&~keep).sum(),remaining=(mask&keep).sum()))
        b.loc[current&~keep,"reason"]=k
    gate("unique_name_and_oid",b.unique)
    gate("included_class",b.family.isin(["Ia","II","Ibc"]))
    b["ra_deg"]=angle(b.RA,True)
    b["dec_deg"]=angle(b.Dec)
    q=b[b.reason.eq("pass")].set_index("oid",verify_integrity=True)
    v=pd.read_parquet(PROC/"broker_alerts.parquet")
    v=v[v.oid.isin(q.index)].copy()
    b["source"]=b.oid.map(v.groupby("oid").source.first()).fillna("no return")
    count=lambda: b.oid.map(v.groupby("oid").size()).fillna(0).astype(int)
    b["returned"]=count()
    gate("alerts_returned",b.returned.gt(0))
    for k in ["ra","dec","magpsf","sigmapsf","rb","mjd","fid"]:
        v[k]=pd.to_numeric(v[k],errors="coerce")
    ra,dec=[np.radians(v.oid.map(q[k])) for k in ["ra_deg","dec_deg"]]
    sep=np.sin((np.radians(v.dec)-dec)/2)**2+np.cos(dec)*np.cos(np.radians(v.dec))*np.sin((np.radians(v.ra)-ra)/2)**2
    v=v[sep.le(np.sin(np.radians(3/3600)/2)**2)].copy()
    gate("position_3arcsec",count().gt(0))
    pos=v.isdiffpos.astype(str).str.lower().isin(["1","1.0","t","true"])
    reliable=v.dubious.astype(str).str.lower().isin(["0","0.0","false","f"]) | (v.source.eq("Fink")&v.dubious.eq("unavailable"))
    v=v[pos&reliable&v.rb.ge(.55)&v.magpsf.between(0,40,inclusive="neither")&v.sigmapsf.gt(0)&
        v.fid.isin([1,2])&v.pid.notna()&np.isfinite(v.mjd)].copy()
    gate("clean_positive_gr",count().gt(0))
    v["flux"]=10**(.4*(27.5-v.magpsf))
    v["sigma"]=v.flux*v.sigmapsf*.4*np.log(10)
    v=v[v.flux>=3*v.sigma].sort_values(["oid","mjd","pid","fid","rb"],ascending=[True,True,True,True,False])
    v=v.drop_duplicates(["oid","pid","fid"]).copy()
    gate("sn3_deduplicated",count().gt(0))
    v["offset"]=v.mjd-v.oid.map(q.mjd)
    v=v[v.offset.between(-60,90)].copy()
    v=v[(v.mjd-v.groupby("oid").mjd.transform("min"))<=90].copy()
    gate("episode_window",count().gt(0))
    v["night"]=np.floor(v.mjd)
    b["n"]=count()
    b["nights"]=b.oid.map(v.groupby("oid").night.nunique()).fillna(0).astype(int)
    b["trigger"]=b.oid.map(v.groupby("oid").mjd.min())
    gate("two_nights",b.nights.ge(2))
    gate("six_points",b.n.ge(6))
    for name,mask,minimum in [("g",v.fid==1,2),("r",v.fid==2,2),("pre",v.offset<-.005,1),("post",v.offset>.005,1)]:
        b["n_"+name]=b.oid.map(v[mask].groupby("oid").size()).fillna(0).astype(int)
        gate(name+"_coverage",b["n_"+name].ge(minimum))
    save(pd.DataFrame(summary),"cutflow.csv")
    save(b.groupby(["year","source","family","reason"]).size().reset_index(name="N"),"source_attrition.csv")
    save(pd.crosstab(b.reason,b.family),"first_failure.csv",True)
    save(b.groupby(["year","family","reason"]).size().reset_index(name="N"),"cutflow_year.csv")
    v["band"]=v.fid-1
    cols=["oid","pid","mjd","band","flux","sigma","magpsf","sigmapsf","rb"]
    v[v.oid.isin(b.loc[b.reason.eq("pass"),"oid"])][cols].to_parquet(PROC/"clean_alerts.parquet",index=False)
    b.to_parquet(PROC/"screen.parquet",index=False)
    print(pd.crosstab(b.reason,b.family))
def prior():
    b=pd.read_parquet(PROC/"screen.parquet")
    b=b[b.reason.eq("pass")].copy()
    d,l,t=load()
    prev=pd.read_csv(P/"v10_nppp/results/sensitivity/panel.csv",index_col="oid")
    recent=pd.read_csv(P/"v10_n4/results/roster.csv",index_col="oid")
    groups=dict(early=d,training_or_other_role=t,late=l,supplement=prev.drop(l.index),old_2026=recent)
    def flag(frame):
        return b.oid.isin(frame.index)|b.parent.isin(frame.parent.str.lower().str.replace("^(?:sn|at)(?=20)","",regex=True))
    for name,g in groups.items():
        b[name]=flag(g)
    b["previously_used"]=b[list(groups)].any(axis=1)
    assert b.oid.is_unique and b.parent.is_unique
    reg=pd.read_csv(P/"v101_102i/backfill.csv")
    b["identity_registry"]=b.parent.isin(reg.parent)
    b["why"]=np.select([b.early,b.late,b.supplement,b.training_or_other_role,b.old_2026,b.identity_registry,b.year.ge(2026).to_numpy(bool)],
        ["earlier panel","later panel","type-selected supplement","other training-manifest role","other 2026 roster","prior registry only","2026 outside matched IDs"],
        default="absent from matched manifests, reason unknown")
    ibc=b[b.family=="Ibc"]
    save(ibc[["oid","parent","year","type",*groups,"previously_used","identity_registry","why"]],"Ibc_prior.csv")
    save(pd.crosstab(ibc.year,ibc.why),"Ibc_prior_year.csv",True)
    save(b.groupby(["year","family","previously_used"]).size().reset_index(name="N"),"eligibility_year.csv")
    b.to_parquet(PROC/"eligible.parquet",index=False)
    print(pd.crosstab(ibc.year,ibc.previously_used))
def assemble():
    from evidence import corroborate
    b=pd.read_parquet(PROC/"eligible.parquet").sort_values("oid")
    b=corroborate(b)
    a=pd.read_parquet(PROC/"clean_alerts.parquet")
    assert b.oid.is_unique and b.parent.is_unique and not a.duplicated(["oid","pid","band"]).any()
    assert set(a.oid)==set(b.oid)
    assert a.groupby("oid").size().eq(b.set_index("oid").n).all()
    assert (a.groupby("oid").mjd.agg(lambda z:z.max()-z.min())<=90).all()
    b["peak_year"]=b.year
    b["ebv"]=pd.to_numeric(b.A_V,errors="coerce")/3.1
    b["classification_utc"]=pd.NaT
    b["label_source"]="BTS reported type"
    cols=["oid","parent","type","family","peak_year","classification_utc","label_source","ra_deg","dec_deg","ebv","trigger","n","previously_used","identity_registry","source"]
    z=a.merge(b[cols+["tns_match","tns_conflict","spectrum_link"]],on="oid",validate="many_to_one")
    z.to_parquet(PROC/"oanet08_dataset.parquet",index=False)
    summary=pd.crosstab(b.year,b.family)
    summary["N"]=summary.sum(axis=1)
    summary["new_Ibc"]=b[b.family.eq("Ibc")&~b.previously_used].groupby("year").size().reindex(summary.index,fill_value=0)
    summary["share"]=[prop(int(x),int(n)) for x,n in zip(summary.Ibc,summary.N)]
    save(summary,"usable.csv",True)
    sources=pd.crosstab(b.source,b.family)
    save(sources,"source_usable.csv",True)
    audit=b.groupby("family")[["tns_match","tns_conflict","spectrum_link"]].sum().astype(int)
    save(audit,"label_check_summary.csv",True)
    batches=pd.read_csv(OUT/"alert_batches.csv")
    src=json.loads((RAW/"BTS.json").read_text())
    stat=dict(eligible=len(b),visits=len(z),Ibc=int(summary.Ibc.sum()),unmatched_Ibc=int(summary.new_Ibc.sum()),
              start=int(summary.index.min()),end=int(summary.index.max()),catalog=src["rows"],
              queries=int(batches.requested.sum()),returned=int(batches.returned.sum()),missing_ebv=int(b.ebv.isna().sum()))
    write(OUT/"dataset.json",json.dumps(stat,indent=2))
    print(stat,summary.to_string(),sep="\n")
    write("data/DATA_CARD.md",f"""# OANet 0.8 data card | Surya
## Coverage

The [Caltech BTS export]({src['url']}) at {src['utc']} returned {src['rows']} raw entries. We preserved every category and screened {stat['queries']} distinct survey IDs with reported types. Detections exist for {stat['returned']} in [ALeRCE TAP](https://tap.alerce.online/tableinfo/ztf.detection) archives or [Fink](https://doc.ztf.fink-broker.org/services/search/objectid/). See data/raw for the snapshot, queries and cached extracts. The file list in results/cached_alert_files.csv identifies the original archived inputs outside this directory. Replays use cached responses. The catalog is updated over time.

Live TAP timed out. Fink supplied missing episodes. Only the ALeRCE subset satisfies the original broker flag requirement. Fink returns its own valid alerts without the ALeRCE dubious flag. The [contingency](../preregistration/2026-12-20_broker_addendum.md) keeps one source per object. A shared rb cutoff does not guarantee identical selection. The rows below give usable counts by source.

{md(sources.reset_index())}

[Caltech documents](https://sites.astro.caltech.edu/ztf/bts/explorer_info.html) the type as a TNS classification and peakt as JD minus 2458000. The download does not attest a spectrum or classification timestamp for each row. We therefore describe these as catalog labels. All calendar counts here use observed peak year. The final year is incomplete. No conversion of discovery dates into classification dates was made.

The table contains {len(z)} g/r alert rows from {len(b)} unique transients, with {stat['Ibc']} Ibc. Of those {stat['unmatched_Ibc']} are absent from the checked prior model role and scoring manifests. Absence alone does not certify untouched data. The [audit](../results/Ibc_prior.csv) distinguishes known prior roles, identity-only references and unknown reasons. The dataset keeps one row per observation and repeats object fields. Group exclusively by unique parent, never sample rows. Object ID, coordinates, year, type, prior use and raw quality flags cannot be classifier features.

{md(summary.reset_index())}

## Label corroboration

The local public Fink TNS snapshots and [WISeREP inventory](https://github.com/sidchaini/Death-and-Taxes/blob/729ad16246c7d1675e529e80fd1439fbeb596499/all_wiserep_spectra.csv) are cross-checks only. A match requires normalized IAU name, position within three arcseconds and identical type. A TNS conflict means a named row disagreed on type or position. Missing rows and ambiguous joins are distinct from conflicts. Spectrum links require public object spectra with an ID. The inventory has limited date coverage. A metadata link does not establish a new spectral review or a classification receipt. Never use these flags as features. Audit any conflicts before locking.

{md(audit.reset_index())}

## Selection

The [selection plan](../preregistration/2026-12-20_data.md) specifies the cuts. The primary endpoint includes only literal Ib, Ic, Ic-BL and Ib/c. Controls are Ia and II families including IIb. Exclude rare subtypes, uncertain labels and non-supernovae. The [attrition table](../results/cutflow.csv) includes classes excluded at the endpoint step. Alert filtering is applied to the observations first. A parent fails an alert step when no valid row survives.

BT​S and ALeRCE reflect spectroscopic follow-up, alert thresholds and survey availability. Requiring peak coverage favors well-observed events. No forced photometry, nondetections or archival limits were imputed. Flux uses a 27.5 zero point and first-order magnitude-error propagation. The BTS extinction proxy is A_V divided by 3.1 ({stat['missing_ebv']} missing). No distances or class labels enter the photometric design. Differences in reference products and cadence can create dependence. This dataset cannot establish prospective performance.
""".replace("\u200b",""))
if __name__=="__main__":
    for i,func in enumerate([cuts,prior,assemble],4):
        if len(sys.argv)==1 or str(i) in sys.argv:
            with run(3,f"3.{i}"):
                func()
