"""Assemble a quarantined measurement bank and pre-label partitions, without fitting."""
from screen import *
from fetch import candidates,query,LIMIT,START

def closeout(out):
    manifest=json.loads((OLD/"manifest.json").read_text())
    assert all(sha(OLD/p)==h for p,h in manifest.items())
    preds=pd.read_csv(OLD/"results/predictions.csv")
    d=preds[preds.source=="public_control"].copy()
    assert d.oid.nunique()==38 and d.truth.eq(0).all()
    assert not d.duplicated(["oid","method"]).any()
    assert d.call.eq(d.prob.gt(d.cut)).all()
    d["operational_alert"]=d.call & (1-d.abstain)
    d["decision"]=np.select([d.abstain.eq(1),d.call.eq(1)],["abstain","alert"],default="no_alert")
    d["allowed_role"]="diagnostic_only"
    d["control_label"]=d.subtype.replace({"WD_family":"thermonuclear_SN_family"})
    save(out/"pilot01_calls.csv",d)
    agg=d.groupby(["fold","method"]).agg(parents=("oid","size"),raw_FP=("call","sum"),
                operational_FP=("operational_alert","sum"),abstentions=("abstain","sum")).reset_index()
    agg["abstention_fraction"]=agg.abstentions/agg.parents
    agg["coverage"]=1-agg.abstention_fraction
    agg["raw_FPR"]=agg.raw_FP/agg.parents
    agg["operational_alert_fraction"]=agg.operational_FP/agg.parents
    agg["FPR_among_decided"]=agg.operational_FP/(agg.parents-agg.abstentions).replace(0,np.nan)
    save(out/"pilot01_summary.csv",agg)
    save(out/"inspected_controls.csv",d[d.method=="specialists"][["oid","fold","control_label","allowed_role"]])


def bianco(out):
    z=viz("snsample")
    a,b=viz("table5"),viz("table6")
    keys=["SN","MJD","Code","Filt"]
    assert a[keys].equals(b[keys]) and not a.duplicated(keys).any()
    assert set(z.SN)==set(a.SN)
    z["rows"]=z.SN.map(a.SN.value_counts())
    assert z.rows.eq(z.Nn.astype(int)).all() and z.rows.eq(z.Ns.astype(int)).all()
    for t in [a,b]:
        t["mjd"]=pd.to_numeric(t.MJD)
        t["mag"]=pd.to_numeric(t.mag)
        t["e_mag"]=pd.to_numeric(t.e_mag)
        assert np.isfinite(t[["mjd","mag","e_mag"]]).all().all()
        assert t.mjd.lt(STOP).all()
    a["standard_mag"],a["standard_error"]=b.mag,b.e_mag
    a["native_band"]="CfA/"+a.Code+"/"+a.Filt
    a["parent"]="SN"+a.SN
    a["measurement_ok"]=a.e_mag.gt(0)
    a["role"]="previous_identity_excluded"
    a["use_as_ztf"]=False
    save(out/"bianco_measurements.csv.gz",a)
    z["optical"]=z.SN.isin(a.SN[a.Code!="PAIRITEL"])
    z["nir"]=z.SN.isin(a.SN[a.Code=="PAIRITEL"])
    z["status"]="prior_id"
    assert z.r_Sp.ne("").all()
    save(out/"bianco_inventory.csv",z[["SN","Type","r_Sp","CfA","Gal","rows","optical","nir","status"]])
    print("Bianco observations",len(a),int(z.optical.sum()),int(z.nir.sum()))


def profile(v):
    if not len(v):
        return dict(n=0,nights=0,span=0.,rise=0.,late=0.,pairs=0,bands=0,phase_support=False)
    t=v.mjd.values
    g,r=[v[v.band.eq(f)] for f in "gr"]
    pairs=int((abs(g.mjd.values[:,None]-r.mjd.values)<1.5).any(axis=1).sum())
    pivot=r if len(r) else g
    peak=pivot.loc[pivot.flux.idxmax(),"mjd"]
    rise=peak-t.min()
    late=t.max()-peak
    nights=len(np.unique(np.floor(t)))
    return dict(n=len(v),nights=nights,span=t.max()-t.min(),rise=rise,late=late,pairs=pairs,bands=v.band.nunique(),
            phase_support=bool(nights>=10 and t.max()-t.min()>=20 and len(r)>=3 and rise>=2 and late>=5 and pairs>=2))


def clean(ledger):
    a=pd.read_csv(RAW/"detections.csv",dtype={"pid":str})
    assert len(a)<25000 and set(a.oid)<=set(ledger.index)
    assert a.mjd.between(START,STOP,inclusive="left").all() and a.fid.isin([1,2]).all()
    ref=ledger.loc[a.oid]
    sep=dist(np.linalg.norm(xyz(a.ra,a.dec)-xyz(ref.ra,ref.dec),axis=1))
    a["offset_arcsec"]=sep
    a["flux"]=10**(.4*(27.5-a.magpsf))
    a["sigma"]=a.flux*.4*np.log(10)*a.sigmapsf
    a["band"]=a.fid.map({1:"g",2:"r"})
    a["quality"]=(a.offset_arcsec.le(3)&a.isdiffpos.eq(1)&a.dubious.eq(False)&a.rb.ge(.55)&
                  a.magpsf.between(0,40,inclusive="neither")&a.sigmapsf.gt(0)&a.flux.ge(3*a.sigma))
    exposure=["oid","pid","fid"]
    a["source_row"]=np.arange(len(a))
    a=a.sort_values(["oid","mjd","pid","quality","offset_arcsec","source_row"],
                    ascending=[True,True,True,False,True,True])
    assert a.groupby(exposure).mjd.nunique().max()==1
    a["repeat"]=a.duplicated(exposure)
    a["retained"]=a.quality & ~a.repeat
    good=a.loc[a.retained]
    a["day"]=a.mjd-a.oid.map(good.groupby("oid").mjd.min())
    a["in_window"]=a.retained&a.day.between(0,90)
    return a


def other_sources(c):
    import gzip
    # Compare only names from the old bulk catalog and earlier analysis rosters.
    with gzip.open(R/"v101_102e/sources/bts2026.gz","rt") as f:
        archived={s["ZTFID"] for s in csv.DictReader(line for line in f if line.strip()) if float(s["peakt"])+57999.5<STOP}
    c["in_bulk_snapshot"]=c.index.isin(archived)
    seen=set()
    for f in ["blind_screen","frame","events","draw","bts_check","counterparts"]:
        raw=pd.read_csv(R/"v101_102e/results"/(f+".csv"),dtype=str,keep_default_na=False,
                        usecols=lambda col:col in "candidate parent alias_list oid object_id ZTFID".split())
        for value in raw.to_numpy().flatten():seen.update(names(value))
    c["additional_use"]=[bool(names(r.Index,r.alias)&seen) for r in c.itertuples()]
    assert not c.additional_use.any()


def bts(out):
    allrows=pd.read_csv(D/"identity/screen.csv",keep_default_na=False)
    b=allrows.loc[allrows.source=="BTS"].set_index("oid",verify_integrity=True)
    q=pd.read_csv(RAW/"bts_quality.csv",dtype=str,keep_default_na=False).set_index("ZTFID",verify_integrity=True)
    assert (q.peakt.astype(float)+57999.5).lt(STOP).all() and q.index.isin(b.index).all()
    assert (q.type.str.replace("^SN ","",regex=True)==b.loc[q.index].source_type).all()
    sub=b.loc[q.index]
    save(out/"bts_quality_counts.csv",sub.groupby(["subtype","status"]).size().rename("n").reset_index())
    c=candidates().set_index("oid",verify_integrity=True)
    c["quality_sample"]=c.index.isin(q.index)
    other_sources(c)
    visits=clean(c)
    retained=visits[visits.in_window]
    c["trigger"]=retained.groupby("oid").mjd.min()
    c["observable_days"]=np.minimum(90.,STOP-c.trigger)
    c["horizon_status"]=np.select([c.trigger.isna(),c.trigger+90>=STOP],["no_trigger","censored"],default="receipt_required")
    c["host_status"]="unresolved"
    c["classification_review"]="public_label_only"
    c["approved"]=False
    c["partition"]="quarantine"
    c["reason"]="independent_identity_spectrum_and_coverage_required"
    details=[]
    for oid in c.index:
        details.append(dict(oid=oid,**profile(retained[retained.oid==oid])))
    c=c.join(pd.DataFrame(details).set_index("oid"))
    save(out/"bts_candidates.csv",c.reset_index())
    save(out/"ztf_audit.csv",visits)
    save(out/"ztf_visits.csv",retained)
    save(out/"training_bank.csv",c[c.approved].reset_index())
    print(c[["alias","subtype","n","nights","span","pairs","phase_support","horizon_status"]].round(2).to_string())
    print("Rows",len(visits),len(retained),"quality",len(q))
    assert not c.approved.any()
    return c,retained


def run(out):
    h=json.loads((D/"identity/identity_lock.json").read_text())
    assert all(sha(D/"identity"/p)==value for p,value in h.items())
    out.mkdir()
    closeout(out)
    bianco(out)
    c,v=bts(out)
    dump(out/"access.json",dict(upper_exclusive_mjd=STOP,endpoint=LIMIT,query=query(),
        BTS="https://sites.astro.caltech.edu/ztf/bts/explorer.php?f=s&format=csv&startpeakdate=2018-01-01&endpeakdate=2026-11-30&subsample=all",
        BTS_quality="https://sites.astro.caltech.edu/ztf/bts/explorer.php?f=s&format=csv&startpeakdate=2018-01-01&endpeakdate=2026-11-30&subsample=sn&classstring=&endpeakmag=19.0&purity=y&quality=y",
        VizieR="https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/213/19/{table}&-out.all&-out.max=unlimited",
        files={f.name:sha(f) for f in RAW.iterdir() if f.is_file()}))


if __name__=="__main__":run(Path(sys.argv[1]))
