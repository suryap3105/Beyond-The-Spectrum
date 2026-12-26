"""Array integrity and descriptive feature contrasts only. No fitted labels."""
from core6 import *
import numpy as np
import zipfile
from scipy.ndimage import median_filter
LINES={"Halpha":6562.8,"Hbeta":4861.3,"HeI5876":5875.6,"HeI6678":6678.2,"HeI7065":7065.2,
       "FeII5169":5169.0,"SiII6355":6355.,"OI7774":7774.,"CaII8542":8542.}
BANDS=((6860,6950),(7160,7340),(7580,7700),(8100,8400))
def integrity(a):
    data=np.asarray(a,float)
    if data.ndim!=2 or data.shape[1] not in (2,3) or len(data)<10:raise ValueError("array shape")
    x,y=data[:,0],data[:,1]
    if not np.isfinite(data).all() or np.any(x<=0) or not (np.diff(x)>0).all():raise ValueError("invalid, duplicate or unordered samples")
    if data.shape[1]==3 and not np.all(data[:,2]>0):raise ValueError("invalid flux errors")
    return data
def rest(x,z):
    if not np.isfinite(z) or z<=-1:raise ValueError("invalid redshift")
    return x/(1+z)
def analyze(a,z):
    arr=integrity(a);x,y=arr[:,0],arr[:,1];r=rest(x,z)
    mask=np.logical_or.reduce([(x>=l)&(x<=h) for l,h in BANDS])
    step=np.median(np.diff(x));gaps=np.flatnonzero(np.diff(x)>3*step)
    scale=1.4826*np.median(abs(np.diff(y)-np.median(np.diff(y))))/np.sqrt(2)
    var=arr.shape[1]==3
    noise=arr[:,2] if var else np.full(len(y),scale)
    sn=float(np.median(y[~mask]))/scale if scale>0 and (~mask).any() else None
    continuum=median_filter(y,size=max(5,min(len(y)//2,int(350/step))|1),mode="nearest")
    jump=np.flatnonzero(np.abs(np.diff(y))>12*scale) if scale else []
    flags=dict(samples=len(x),sampling_A=float(step),variance_available=var,signal_to_noise="unknown" if not var else float(np.median(y/noise)),
         snr_difference_proxy=sn,gaps_after="|".join(map(str,gaps)),jumps_after="|".join(map(str,jump)),telluric_pixels=int(mask.sum()),
         continuum_positive_fraction=float(np.mean(continuum>0)),invalid_samples=0,duplicates=0)
    details=[]
    for name,line in LINES.items():
        region=(r>=.90*line)&(r<=.99*line)
        use=region&~mask&(continuum>0)
        m=np.flatnonzero(use)
        rec=dict(transition=name,reference_A=line,samples=len(m),masked=int((region&mask).sum()),
                 deepest_rest_A="",depth="",contrast_over_noise_proxy="",formal_significance="unknown",
                 interpretation="coverage gap" if len(m)<5 else "unassigned possible blend")
        if len(m)>=5:
            j=m[np.argmax(1-y[m]/continuum[m])]
            rec.update(deepest_rest_A=float(r[j]),depth=float(1-y[j]/continuum[j]),
                       contrast_over_noise_proxy=float((continuum[j]-y[j])/noise[j]) if noise[j]>0 else "")
        details.append(rec)
    return flags,details,r,mask

def packets(out):
    p=out/"spectra";p.mkdir(parents=True,exist_ok=True)
    reg=[]
    for row in rows(V/"packets/private_crosswalk.csv"):
        if row["spectrum_present"]!="True":continue
        code=row["case"];src=V/"packets/reader"/code
        files={f.name:sha(f) for f in src.iterdir()}
        require(hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==row["packet_sha256"],"packet mismatch")
        dest=p/(code+".zip")
        with zipfile.ZipFile(dest,"x") as z:
            for f in sorted([*src.iterdir(),W/"READER.md",W/"sign_reader.py"]):
                name=code+"/"+f.name if f.parent==src else f.name
                z.writestr(zipfile.ZipInfo(name,date_time=(2000,1,1,0,0,0)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        reg.append(dict(parent=row["oid"],case=code,reader_file=dest.name,archive_sha256=sha(dest),
                        packet_sha256=row["packet_sha256"],reader_count=0,required=2,hold=True))
    require(len(reg)==4,"review census")
    save(p/"curator.csv",reg)
def process(out):
    p=out/"spectra";packets(out)
    records=[];features=[];phases=[];restindex=[]
    dates={r["oid"]:r for r in rows(W/"evidence/time_review.csv")}
    table={r["oid"]:r for r in rows(T/"identity/review_queue.csv")}
    candidates=rows(V/"hosts/candidates.csv")
    for c in parents():
        name=c["parent"];obj,src,e=original(name)
        phot=[a for a in obj.get("photometry",[]) if a.get("u_time")=="MJD" and a.get("magnitude") and a.get("time")
                and not any(k in a for k in ("upperlimit","lowerlimit","model","host","includeshost","realization"))]
        peaks={}
        for a in phot:
            key="|".join(str(a.get(k,"unknown")) for k in ("telescope","instrument","source","band","system"))
            if key not in peaks or float(a["magnitude"])<float(peaks[key][1]):peaks[key]=[a["time"],a["magnitude"]]
        date=dates.get(name,{})
        phases.append(dict(parent=name,discovery="|".join(val(obj,"discoverdate")) or "unknown",
          discovery_HJD_minus2450000=date.get("discovery_HJD_minus_2450000",""),first_uncensored_mjd=min([a["time"] for a in phot],key=float,default="unknown"),
          first_detection_mjd="unknown",first_five_sigma_proxy_mjd=min([a["time"] for a in phot if a.get("e_magnitude") and 0<float(a["e_magnitude"])<=1/(2*math.log(10))],key=float,default="unknown"),
          brightest_by_config=json.dumps(peaks,sort_keys=True),catalog_maximum=val(obj,"maxdate"),published_V=table.get(name,{}).get("vmax_table","unknown"),
          published_error=table.get(name,{}).get("vmax_error","unknown"),approx_difference_days=date.get("discovery_minus_table_days_approx",""),
          estimated_peak="unknown",explosion="unknown",spectroscopic_phase="unknown",phase_error="unknown",verified=False,
          timing_conflict=name=="OGLE-2013-SN-134"))
        for i,s in enumerate(obj.get("spectra",[])):
            key=digest([name,i,sha(src)])[:20]
            unknown="unknown";zlist=set(val(obj,"redshift")+val(obj,"hostredshift"))
            zlist.update(r["host_z"] for r in candidates if r["parent"]==name and r["host_z"])
            if s.get("redshift"):zlist.add(str(s["redshift"]))
            a=integrity(s["data"]);x=a[:,0]
            dump(p/"raw"/(key+".json"),s)
            require(s["u_wavelengths"]=="Angstrom","unsupported units")
            for ztext in sorted(zlist or ["unknown"]):
                flags,details,r,mask=analyze(a,float(ztext) if ztext!="unknown" else 0.)
                if ztext=="unknown":continue
                for row in details:features.append(dict(parent=name,spectrum_id=key,z_hypothesis=ztext,**row))
                restindex.append(dict(parent=name,spectrum_id=key,z=ztext,rest_start_A=r[0],rest_end_A=r[-1],selected=False))
            instrument=s.get("instrument","unknown")
            rec=dict(spectrum_id=key,parent_id=name,source_archive=e.get("repository","OSC"),source_url=e.get("url","unknown"),
                    source_refs=s.get("source","unknown"),original_filename=s.get("filename","unknown"),sha256=sha(p/"raw"/(key+".json")),
                    parent_blob_sha256=sha(src),observatory="ESO" if "NTT" in instrument or "VLT" in instrument else "unknown",
                    telescope=s.get("telescope","NTT" if "NTT" in instrument else "VLT" if "VLT" in instrument else "unknown"),
                    instrument=instrument,observation_date=s.get("time",unknown),time_unit=s.get("u_time",unknown),
                    exposure_time=s.get("exptime",1500 if name=="PS1-14qg" else unknown),
                    wavelength_start=x[0],wavelength_end=x[-1],wavelength_unit=s["u_wavelengths"],flux_unit=s.get("u_fluxes",unknown),
                    flux_calibration=unknown,wavelength_calibration=unknown,redshift=s.get("redshift",unknown),
                    alternatives="|".join(sorted(zlist)),redshift_source="spectrum metadata if present. See source claims for alternatives",
                    extinction_correction=unknown,host_subtraction=unknown,telluric_correction=unknown,resolution=unknown,
                    host_contamination=unknown,phase=unknown,phase_uncertainty=unknown,independent=False,**flags)
            records.append(rec)
    save(p/"inventory.csv",records);save(p/"features.csv",features);save(p/"rest_frames.csv",restindex)
    save(p/"phases.csv",phases)
    return records,phases
