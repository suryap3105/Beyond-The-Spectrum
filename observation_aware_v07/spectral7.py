"""Descriptive wavelength and velocity diagnostics. No element or subtype labels inferred."""
from base7 import *
import numpy as np
from scipy.ndimage import median_filter
BANDS=((6860,6950),(7160,7340),(7580,7700),(8100,8400))
LINES=dict(HeI5876=5875.6,HeI6678=6678.2,HeI7065=7065.2,Halpha=6562.8,Hbeta=4861.3,FeII5169=5169.,SiII6355=6355.,OI7774=7774.,CaII8542=8542.)
def validate(data):
    a=np.array(data,dtype=float)
    need(a.ndim==2 and a.shape[1] in [2,3] and len(a)>=10 and np.isfinite(a).all(),'array')
    need((a[:,0]>0).all() and (np.diff(a[:,0])>0).all(),'wavelength')
    if a.shape[1]==3:need((a[:,2]>0).all(),'uncertainty')
    return a
def velocity(lam,rest):
    r=(lam/rest)**2
    return 299792.458*(r-1)/(r+1)
def sample(x,y):
    clean=np.median(np.abs(y))
    need(clean>0 and np.isfinite(clean),'empty flux')
    scale=np.median(np.diff(x))
    smooth=median_filter(y,size=max(5,min(len(x)//2,int(350/scale))|1),mode="nearest")
    mask=np.logical_or.reduce([(x>=a)&(x<=b) for a,b in BANDS])
    return y/clean,smooth,mask
def diagnostics(x,y,z):
    need(math.isfinite(z) and z>-1,'redshift')
    _,continuum,mask=sample(x,y);rest=x/(1+z);out=[]
    for line,w in LINES.items():
        region=(rest>=.9*w)&(rest<=.99*w)
        good=region&~mask&(continuum>0)
        inds=np.flatnonzero(good);v=None;deep=None;depth=None
        if len(inds)>=5:
            j=inds[np.argmin(y[inds]/continuum[inds])]
            depth=1-y[j]/continuum[j]
            if depth>0:
                deep=rest[j];v=velocity(deep,w)
        out.append(dict(line=line,reference=w,trough=deep,depth=depth,velocity_km_s=v,
            velocity_screen="unavailable" if v is None else "within broad search" if -30000<=v<=-3000 else "edge",
            masked_samples=int((mask&region).sum()),samples=len(inds),possible_blend=True,host_contamination="unknown",
            phase_consistency="unverified",telluric_overlap=bool((mask&region).any()),formal_detection=False))
    for r in out:
        group='HeI' if r['line'].startswith('HeI') else 'H' if r['line'].startswith('H') else None
        vs=[j['velocity_km_s'] for j in out if group and j['line'].startswith(group) and
            (group!='H' or not j['line'].startswith('He')) and j['velocity_km_s'] is not None]
        spread=max(vs)-min(vs) if len(vs)>1 else None
        r.update(comparable_lines=len(vs),velocity_span_km_s=spread,
            multi_line_screen="insufficient" if spread is None else "close" if spread<=2000 else "dispersed")
    return out

def build(v,o):
    root=o/'spectroscopy'
    cases={r['parent']:r for r in rows(v/'spectra/curator.csv')}
    audit=[];features=[];packets=[];frames=[]
    for row in rows(v/'spectra/inventory.csv'):
        sid=row['spectrum_id'];n=row['parent_id']
        p=v/'spectra/raw'/(sid+'.json')
        need(sha(p)==row['sha256'] and row['wavelength_unit']=='Angstrom','spectrum integrity')
        source=read(p);a=validate(source['data']);x,y=a[:,:2].T
        put(root/'raw'/p.name,p.read_bytes())
        norm,continuum,mask=sample(x,y)
        table(root/'normalized'/(sid+'.csv.gz'),(dict(wavelength_A=xx,relative_flux=yy,telluric=bool(mm))for xx,yy,mm in zip(x,norm,mask)))
        for j,z in enumerate(filter(None,row['alternatives'].split('|'))):
            zf=float(z)
            features.extend(dict(parent=n,spectrum=sid,z=z,**f) for f in diagnostics(x,y,zf))
            file=sid+'_'+str(j)+'.csv.gz'
            table(root/'rest_frame'/file,(dict(wavelength_A=xx,flux_native=yy) for xx,yy in zip(x/(1+zf),y)))
            frames.append(dict(parent=n,spectrum=sid,z=z,file=file,selected=False))
        row.pop('snr_difference_proxy',None)
        audit.append(dict(row,signal_to_noise='unsupported',original_retrieved='unknown',configuration=source.get('instrument','unknown'),
                          raw_origin='0.6 frozen OSC extraction',variance_used=False))
        if n not in cases:continue
        old=cases[n]
        with zipfile.ZipFile(v/'spectra'/old['reader_file']) as z:
            b=z.read(old['case']+'/spectrum.csv')
            need(np.array_equal(np.loadtxt(io.BytesIO(b),delimiter=',',skiprows=1),a),'blind packet mismatch')
        code='SP-'+h(b)[:10]
        form=dict(packet_id=code,reader_id='',identity_blinded=None,features=[],helium_assessment='',hydrogen_assessment='',
                  velocity_consistency=None,phase_assessment=None,alternative_explanations=[],confidence=None,limitations=[],
                  signed_at=None,family='',subtype='',informative=None,rationale='')
        meta=dict(packet_id=code,wavelength_unit='Angstrom',flux_unit=row['flux_unit'],redshift_alternatives=row['alternatives'],
                  resolution='unknown',variance='unavailable',phase='unverified',samples=len(x),array_sha256=h(b))
        dest=root/'packets'/(code+'.zip')
        archive(dest,{'spectrum.csv':b,'metadata.json':enc(meta),'response.json':enc(form),
                  'READER.md':(D/'reader7.md').read_bytes(),'sign.py':(D/'sign7.py').read_bytes()})
        packets.append(dict(parent=n,spectrum=sid,packet_id=code,packet_hash=sha(dest),spectrum_hash=h(b),samples=len(x),
                 readers=0,needed=2,independent=False,decision='WITHHELD'))
        dump(root/'reports'/(code+'.json'),dict(parent=n,code=code,reviewed=False,assessments=[],decision='WITHHELD',
            blockers=['two blinded assessments','feature and phase adjudication','original calibration and error provenance']))
    need(len({p['packet_id'] for p in packets})==4==len(packets),'packet count')
    table(root/'quality/inventory.csv',audit)
    table(root/'rest_frame/index.csv',frames)
    table(root/'features/diagnostics.csv',features)
    table(root/'reports/curator.csv',packets)
    archive(o/'independent_review/blinded.zip',{p.name:p.read_bytes() for p in (root/'packets').glob('*.zip')})
    dump(root/'responses/received.json',[])
    dump(root/'adjudication/disagreements.json',dict(adjudications=[],assessable_cases=0,disagreements=[]))
    return packets
