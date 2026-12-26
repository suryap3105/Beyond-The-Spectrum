"""Build de-identified review material. The crosswalk never enters the reader zip."""
from evidence import *
import secrets,html,zipfile

FIELDS={"family":["uncertain","thermonuclear","core_collapse","other"],
        "hydrogen":["uncertain","present","absent"],"helium":["uncertain","present","absent"],
        "subtype":["uncertain","Ia","Iax","Ia_pec","II","IIb","IIn","Ib","Ib_pec","Ibn","Ib_c","Ic","Ic_pec","Ic_BL","other"],
        "phase":["unknown","rising","around_maximum","declining","nebular"],
        "informative":["no","yes"],"confidence":["low","medium","high"]}

def plot(x,y):
    # Full native sampling and flux range. No smoothing or line identifications.
    x0,x1=x.min(),x.max()
    y0,y1=y.min(),y.max()
    assert x1>x0 and y1>y0
    points=" ".join(f"{u:.1f},{v:.2f}" for u,v in zip(110+850*(x-x0)/(x1-x0),330-280*(y-y0)/(y1-y0)))
    drawing=['<svg viewBox="0 0 1020 405" role="img" aria-label="Flux density versus wavelength in angstroms">']
    for i in range(6):
        u=110+i*170
        v=330-i*56
        drawing.append(f'<path stroke="#cbd8df" d="M110 {v}H960 M{u} 50V330"/><text x="{u}" y="355">{x0+i*(x1-x0)/5:.0f}</text><text x="53" y="{v+4}">{y0+i*(y1-y0)/5:.2e}</text>')
    drawing.append(f'<polyline points="{points}" stroke="#095c74" fill="none" stroke-width="1.2"/><text x="535" y="390">Wavelength (Å)</text></svg>')
    return "".join(drawing)

def make_html(code,meta,graphic):
    safe=html.escape
    info="".join(f"<tr><th>{safe(k.replace('_',' ').capitalize())}</th><td>{safe(str(v))}</td></tr>"
                 for k,v in meta.items() if k!="case")
    form=""
    if graphic:
        for name,opts in FIELDS.items():
            options="".join(f'<option value="{o}">{o.replace("_"," ")}</option>' for o in opts)
            form+=f'<label>{name.title()}<select name="{name}" required><option value="">Choose</option>{options}</select></label>'
        form+='<label>Unresolved alternatives<input required name="alternatives" placeholder="List alternatives or type none"></label><label>Spectral evidence and phase rationale<textarea required name="rationale" rows="4"></textarea></label><button>Save independent assessment</button>'
    else:form="<p>No transient spectrum is attached. Do not assign a spectral class. Request additional evidence from the curator.</p>"
    return """<!doctype html><html lang="en"><meta charset="utf-8"><title>Independent review · """+code+"""</title>
<style>body{max-width:1020px;margin:auto;padding:2em;font:16px/1.5 system-ui;color:#12344a}th{text-align:left;width:40%}td,th{border-bottom:1px solid #dee6ec;padding:.3em}table,svg{width:100%}svg{text-anchor:middle;font:14px system-ui}form{display:grid;grid-template-columns:1fr 1fr;gap:18px}select,input,textarea,button{font:inherit;display:block;box-sizing:border-box;width:100%;padding:.6em}button{color:white;background:#095c74;cursor:pointer;border:0}h1{letter-spacing:-1px}small{color:#465d71}</style>
<small>INDEPENDENT SPECTRAL REVIEW</small><h1>Case """+code+"""</h1><p>Work independently. Do not search for the transient, consult another assessment or infer a result from missing data.</p>
<table>"""+info+"</table>"+graphic+"""<form id="response">"""+form+"""</form>
<script>document.getElementById('response').onsubmit=e=>{e.preventDefault();let data={case:'"""+code+"""',stage:'spectral',answers:Object.fromEntries(new FormData(e.target))};let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download=data.case+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);};</script></html>"""

def run(dest):
    mapping=D/"private_codes.json"
    q=read(D/"evidence/history.csv")
    ids=set(q.oid[q.oid.isin(OGLE)|q.oid.str.startswith("SDSS")])
    assert len(ids)==9
    if not mapping.exists():dump(mapping,{k:secrets.token_hex(6) for k in sorted(ids)})
    codes=jsonfile(mapping)
    assert set(codes)==ids and len(set(codes.values()))==9
    dest.mkdir()
    reader=dest/"reader"
    reader.mkdir()
    cross=[]
    for name,code in sorted(codes.items(),key=lambda kv:kv[1]):
        case=reader/code
        case.mkdir()
        s=original(name)
        hist=q[q.oid==name].iloc[0]
        sp=s.get("spectra",[])
        z=clean(hist.redshift) or "unavailable"
        meta={"case":code,"redshift":z,"redshift_basis":"catalogue, unverified" if z!="unavailable" else z}
        graphic=""
        if sp:
            a,=sp
            signal=np.asarray(a["data"],dtype=float)
            assert signal.ndim==2 and signal.shape[1]==2 and np.isfinite(signal).all()
            x,y=signal.T
            assert (np.diff(x)>0).all() and a["u_wavelengths"]=="Angstrom"
            meta.update(status="spectrum available",wavelength_A=[float(x.min()),float(x.max())],samples=len(signal),
                 flux_unit=a["u_fluxes"],instrument=a["instrument"],reduction=a.get("reduction","unknown"),
                 pipeline=a.get("survey","unknown"),frame="as supplied, no rest-frame shift applied",
                 uncertainty="absent in source array",extinction="unverified",resolution="not supplied")
            np.savetxt(case/"spectrum.csv",signal,delimiter=",",header="wavelength_A,flux_density",comments="",fmt="%.17g")
            graphic=plot(x,y)+'<p><a href="spectrum.csv">Original numeric samples</a> · The saved assessment is unsigned until independently signed.</p>'
        else:
            assert hist.sdss_sn_spectra=="0" or hist.sdss_sn_spectra==0
            meta.update(status="transient spectrum unavailable",wavelength_A="unknown",reduction="unknown")
        dump(case/"metadata.json",meta)
        (case/"index.html").write_text(make_html(code,meta,graphic),encoding="utf8",newline="\n")
        digest=hashlib.sha256(json.dumps({p.name:sha(p) for p in case.iterdir()},sort_keys=True).encode()).hexdigest()
        cross.append(dict(oid=name,case=code,spectrum_present=bool(sp),packet_sha256=digest,decision="pending"))
    write(dest/"private_crosswalk.csv",cross)
    with zipfile.ZipFile(dest/"blinded_packets.zip","x") as z:
        for f in sorted(reader.rglob("*")):
            if f.is_file():
                entry=zipfile.ZipInfo(f.relative_to(reader).as_posix(),date_time=(2000,1,1,0,0,0))
                z.writestr(entry,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print(len(cross),"packets",sum(r["spectrum_present"] for r in cross),"spectra")

if __name__=="__main__":run(Path(sys.argv[1]))
