"""Versioned packet build and separate, unblinded morphology measurements."""
from origins import *
from packets import make_html, plot
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import numpy as np
import shutil, zipfile, secrets

def packhash(folder):
    digest={f.name:sha(f) for f in folder.iterdir() if f.is_file()}
    return hashlib.sha256(json.dumps(digest,sort_keys=True).encode()).hexdigest()

def bundle(path,files):
    with zipfile.ZipFile(path,"x") as zipf:
        for name,f in sorted(files):
            zipf.writestr(zipfile.ZipInfo(name,date_time=(2000,1,1,0,0,0)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
def morphology(out):
    data=[]
    for parent in OGLE+["PS1-14qg","ESSENCEc022","ESSENCEe141","ESSENCEm010"]:
        obj=original(parent);z=float(obj["redshift"][0]["value"])
        x,y=np.array(obj["spectra"][0]["data"],float)[:,:2].T
        assert np.all(np.diff(x)>0)
        # Diagnostic only. Preserve all original arrays without smoothing for readers.
        for sigma in (2,3,5):
            sm=gaussian_filter1d(y,sigma)
            spread=np.percentile(sm,90)-np.percentile(sm,10)
            loc,props=find_peaks(-sm,prominence=.07*spread,distance=12,width=0)
            for j,i in enumerate(loc):
                rest=x[i]/(1+z)
                if not 4250<rest<7550:continue
                left,right=np.interp([props["left_ips"][j],props["right_ips"][j]],np.arange(len(x)),x)
                data.append(dict(parent=parent,z_assumed=z,sigma_samples=sigma,index=int(i),observed_A=x[i],
                        rest_A=round(rest,2),relative_prominence=round(props["prominences"][j]/spread,4),
                        half_prominence_width_A=round((right-left)/(1+z),2),line_id="unassigned"))
    save(out/"morphology.csv",data)
def run(out):
    ps="PS1-14qg"
    p=D/"packet_code.json"
    if not p.exists():dump(p,{"case":secrets.token_hex(6)})
    code=json.loads(p.read_bytes())["case"]
    old=rows(V/"packets/private_crosswalk.csv")
    assert len(old)==9 and code not in {v["case"] for v in old}
    out.mkdir()
    reader=out/"reader"
    reader.mkdir()
    for x in old:
        src=V/"packets/reader"/x["case"]
        assert packhash(src)==x["packet_sha256"]
        shutil.copytree(src,reader/x["case"])
    case=reader/code;case.mkdir()
    obj=original(ps);a,=obj["spectra"]
    x,y=np.asarray(a["data"],float).T
    assert np.isfinite(x+y).all() and (np.diff(x)>0).all() and len(x)==1015 and a["u_wavelengths"]=="Angstrom"
    meta={"case":code,"redshift":obj["redshift"][0]["value"],"redshift_basis":"catalogue, unverified",
          "status":"spectrum available","wavelength_A":[float(x.min()),float(x.max())],"samples":len(x),
          "flux_unit":a["u_fluxes"],"instrument":a["instrument"],"reduction":a["reduction"],"pipeline":a["survey"],
          "frame":"as supplied, no rest-frame shift applied","uncertainty":"absent in source array",
          "extinction":"unverified","resolution":"not supplied"}
    np.savetxt(case/"spectrum.csv",np.stack((x,y),axis=1),delimiter=",",header="wavelength_A,flux_density",comments="",fmt="%.17g")
    graphic=plot(x,y)+'<p><a href="spectrum.csv">Original numeric samples</a> · The saved assessment is unsigned until independently signed.</p>'
    dump(case/"metadata.json",meta)
    (case/"index.html").write_text(make_html(code,meta,graphic),encoding="utf8",newline="\n")
    old.append(dict(oid=ps,case=code,spectrum_present="True",packet_sha256=packhash(case),decision="pending"))
    save(out/"private_crosswalk.csv",old)
    enabled=sorted(x["case"] for x in old if x["spectrum_present"]=="True")
    assert len(enabled)==4
    files=[(f.relative_to(reader).as_posix(),f) for f in reader.glob("*/*") if f.parent.name in enabled]
    kit=[(k,V/k) for k in ("READER.md","sign_reader.py")]
    bundle(out/"reader_kit.zip",files+kit)
    bundle(out/"new_packet.zip",[(k,f) for k,f in files if f.parent.name==code]+kit)
    morphology(out)
if __name__=="__main__":run(D/"packets")
