"""Curator-side source audit. No probabilities or scores enter eligibility."""
from base4 import *
from sources import blob
from collections import Counter
from itertools import combinations

BROAD="broad_or_uncertain"
OGLE=["OGLE-2013-SN-091","OGLE-2013-SN-134","OGLE15jy"]
NATIVE=["origin","source","telescope","instrument","bandset","band","system","extinction","zeropoint","time_unit","time_scale","phase_origin"]
BAD={"","unknown","missing","none","nan","unresolved","null",r"\n","?","-","n/a"}

def comparable(x,y):
    # Exact metadata matching only creates a candidate for independent calibration review.
    return all(isinstance(x.get(k),str) and x[k].strip().lower() not in BAD and x[k]==y.get(k) for k in NATIVE)

def clean(s):
    return "" if str(s).strip().lower() in BAD else str(s).strip()

def sdss():
    pub=ONE/"public"
    lookup={}
    with (pub/"sdsssn_master.dat2").open() as f:
        cols=next(f).split()
        for line in f:
            rec=dict(zip(cols,line.split()))
            lookup[rec["CID"]]=rec
    spec={}
    for line in (pub/"spectroscopy_table.txt").read_text().splitlines():
        cid=line[:5].strip()
        if cid.isdigit():spec.setdefault(cid,[]).append(line.strip())
    return lookup,spec

def ogle_table():
    with tarfile.open(P/"ogle.tar.gz") as t:
        lines=t.extractfile("table1.tex").read().decode().splitlines()
    return {"OGLE-20"+v[0]:v for r in lines if (v:=[c.strip() for c in r.rstrip("\\ ").split("&")])[0] in
           ("13-SN-091","13-SN-134","12-SN-006")}

def original(oid):
    if oid in jsonfile(A/"archive/archive.json"):
        return read_record(jsonfile(A/"archive/archive.json")[oid])
    entry=jsonfile(P/"targets.json")[oid]
    raw=gzip.decompress((P/"ib"/entry["file"]).read_bytes())
    assert blob(raw)==entry["blob"]
    return json.loads(raw)[oid]

def num(v):
    try:return float(v)
    except (TypeError,ValueError):return np.nan

def native(oid,s,ogle):
    for idx,r in enumerate(s.get("photometry",[])):
        band=r.get("band","")
        mag,err,time=map(num,[r.get("magnitude"),r.get("e_magnitude"),r.get("time")])
        censored=any(str(r.get(k,"")).lower() not in ("","false","0") for k in
                   ["upperlimit","lowerlimit","host","includeshost","realization","model"])
        origin="OSC/"+oid
        source=str(r.get("source",""))
        refs={str(x["alias"]) for x in s.get("sources",[])}
        linked=bool(source) and set(source.split(","))<=refs
        usable=bool(not censored and np.all(np.isfinite([time,mag,err])) and r.get("u_time")=="MJD" and
                  0<time<61375 and band and 0<mag<40 and 0<err<=1/(5*.4*np.log(10)) and linked)
        meta=dict(origin=origin,source=source,telescope=r.get("telescope",""),instrument=r.get("instrument",""),
                  bandset=r.get("bandset",""),band=band,system=r.get("system",""),time_unit=r.get("u_time",""),
                  extinction=str(r.get("mcorrected","")),zeropoint=str(r.get("zeropoint","")),
                  time_scale=r.get("timesystem",""),phase_origin="")
        evidence="raw OSC"
        if oid in ogle and band=="I" and source in ("6,7","5,6"):
            chip=ogle[oid][1].split(".")[1]
            meta.update(telescope="Warsaw 1.3m",instrument="OGLE-IV mosaic CCD "+chip,bandset="Johnson-Cousins")
            evidence="1409.1095 Table 1 and instrument description"
        unknown="|".join(k for k in NATIVE if not clean(meta[k]))
        yield dict(oid=oid,row=idx,**meta,mag=mag,error=err,epoch=time,limit_or_model=censored,
                   metadata_source=evidence,missing=unknown,native_detection=usable,raw_metadata_complete=comparable(meta,meta),
                   use_as_ztf=False,reviewed=False)

def run(out):
    check()
    sd,logs=sdss()
    ogle=ogle_table()
    queue=read(A/"identity/review_queue.csv")
    target=queue[queue.ordinary|queue.subtype.eq(BROAD)].copy()
    assert len(target)==9 and target.oid.str.startswith("SDSS").sum()==6
    history=[];hosts=[];native_rows=[];spec=[];claims=[];ib=[];ref=[];time_checks=[]
    ibsearch=read(D/"search/screen.csv")
    for oid in list(queue.oid)+sorted(jsonfile(P/"targets.json")):
        s=original(oid)
        v=list(native(oid,s,ogle))
        native_rows.extend(v)
        for source in s.get("sources",[]):ref.append(dict(oid=oid,**source))
        for tag in ["claimedtype","host","redshift","alias"]:
            for item in s.get(tag,[]):claims.append(dict(oid=oid,field=tag,claim=item["value"],ref=item.get("source","")))
        host_claims=values(s,"host")
        a=dict(oid=oid,canonical_candidate="",source_host="|".join(host_claims),offset_arcsec="",morphology="",
             status="unresolved",host_verified=False)
        if host_claims:
            a["status"]="candidate_only"
            if len(host_claims)==1 and re.fullmatch(r"(?:NGC|IC)\s*\d+",host_claims[0]):
                a["canonical_candidate"]=host_claims[0].replace(" ","").upper()
        for j,z in enumerate(s.get("spectra",[])):
            spec.append(dict(oid=oid,idx=j,points=len(z.get("data",[])),**{k:z.get(k,"") for k in
                    ("source","instrument","filename","u_time","time","u_fluxes","u_wavelengths","redshift","reduction")}))
        if oid in set(queue.oid):
            rec=queue[queue.oid.eq(oid)].iloc[0]
            entry=dict(oid=oid,table_type=rec.label,preprint=rec.preprint,processed=rec.processed_label,
                       archive_types=rec.OSC_type,transient_spectra=len(s.get("spectra",[])),redshift=rec.z,
                       sdss_class="",sdss_sn_spectra="",sdss_gal_spectra="",sdss_log="",ogle_photo_class="",ogle_spec_type="")
            if oid.startswith("SDSS"):
                cid=oid.split()[-1];m=sd[cid];obs=logs.get(cid,[])
                assert int(m["nSNspec"])==0 and all("Gal" in line for line in obs)
                entry.update(sdss_class=m["Classification"],sdss_sn_spectra=m["nSNspec"],sdss_gal_spectra=m["nGALspec"],
                         sdss_log="|".join(obs),redshift=clean(m["zspecHelio"]) or rec.z)
                if clean(m["objIDHost"]) and int(m["objIDHost"])>0:
                    a.update(canonical_candidate="SDSS:"+m["objIDHost"],host_ra=m["RAhost"],host_dec=m["DEChost"],
                             offset_arcsec=m["separationhost"],status="candidate_only")
            if oid in ogle:
                r=ogle[oid]
                assert abs(angle(r[2],True)-float(rec.ra))<.0001 and abs(angle(r[3])-float(rec.dec))<.0001
                entry.update(ogle_photo_class=r[7],ogle_spec_type=r[9],ogle_dbid=r[1],ogle_atel=r[11])
                a.update(morphology=r[16],offset_arcsec=clean(r[12]))
                peak=min([x for x in v if x["native_detection"]],key=lambda x:x["mag"])
                time_checks.append(dict(oid=oid,discovery_HJD_minus_2450000=r[4],sampled_bright_I_MJD=peak["epoch"],
                    published_V_value=rec.vmax_table,discovery_minus_table_days_approx=float(r[4])+49999.5-float(rec.vmax_table),
                    time_origin_verified=False,phase_review="unresolved"))
            history.append(entry)
        else:
            sr=ibsearch.loc[ibsearch.oid.eq(oid)].squeeze()
            assert sr.status=="name_sky_clear" and sr.category=="Ib"
            good=[x for x in v if x["native_detection"]]
            group=Counter(tuple(x[k] for k in NATIVE) for x in good)
            maximum=max(group.values(),default=0)
            spectra=sum(len(z.get("data",[]))>0 for z in s.get("spectra",[]))
            ib.append(dict(oid=oid,category=sr.category,spectral_files=spectra,photo_rows=len(v),
                 valid_native_detections=len(good),max_single_configuration=maximum,
                 both_available=bool(maximum>=5 and spectra),label_verified=False,eligible=False))
        hosts.append(a)
    out.mkdir()
    write(out/"claims.csv",claims);write(out/"sources.csv",ref);write(out/"history.csv",history)
    write(out/"spectra.csv",spec);write(out/"ib_evidence.csv",ib);write(out/"hosts.csv",hosts)
    write(out/"time_review.csv",time_checks);write(out/"photometry.csv.gz",native_rows)
    meas=pd.DataFrame(native_rows)
    overview=meas.groupby("oid").agg(rows=("row","size"),detected=("native_detection","sum"),
            complete_metadata=("raw_metadata_complete","sum"),filters=("band",lambda x:x[x!=""].nunique()))
    write(out/"photometry_summary.csv",overview.reset_index())
    print(pd.DataFrame(ib)[["oid","spectral_files","photo_rows","valid_native_detections","max_single_configuration"]].to_string(index=False))
    print(overview.sum().to_dict())

if __name__=="__main__":run(Path(sys.argv[1]))
