"""Measure field controls without modifying a survey measurement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import warnings, re
from astropy.io import fits
from astropy.wcs import WCS,FITSFixedWarning
from astropy.coordinates import SkyCoord
from astropy import units as u
from scipy.ndimage import gaussian_filter
from functools import lru_cache

@lru_cache(None)
def controls(n):
    # Select blank apertures using only the independent DR10 r cutout.
    image,h=fits.getdata(R/'acquisition/public'/(n+'.fits'),header=True)
    w=WCS(h).celestial
    r=next(r for r in rows(A/'queue.csv') if r['name']==n)
    target=SkyCoord(float(r['ra']),float(r['dec']),unit='deg')
    y,x=np.indices(image.shape)
    tx,ty=w.world_to_pixel(target)
    a=np.nan_to_num(image,nan=1e6)
    sky=np.nanmedian(image)
    resid=gaussian_filter(abs(a-sky),4)
    grid=np.array([(i,j) for i in range(14,image.shape[1]-14,3) for j in range(14,image.shape[0]-14,3)
                   if 36<.8*math.hypot(i-tx,j-ty)<88 and np.isfinite(image[j,i])])
    selected=[]
    for i,j in sorted(grid,key=lambda p:resid[p[1],p[0]]):
        if all(.8*math.hypot(i-x0,j-y0)>18 for x0,y0 in selected):
            selected.append((i,j))
        if len(selected)==32:break
    need(len(selected)==32,'too few control positions')
    coords=w.all_pix2world(np.array(selected),0)
    return np.vstack([[target.ra.deg,target.dec.deg],coords])

def solution(h):
    # Keep the TPV solution. Do not apply a second, alternative SIP distortion.
    hh=h.copy()
    if 'TPV' in hh.get('CTYPE1',''):
        for k in list(hh):
            if re.fullmatch(r'(?:A|B|AP|BP)_(?:ORDER|\d+_\d+)',k):del hh[k]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FITSFixedWarning)
        w=WCS(hh,naxis=2)
    return w

def project(h,coord):
    return solution(h).all_world2pix(coord,0)

def apertures(data,xy,fwhm,bad):
    # Gaussian matched filter plus local constant. Return aperture amplitude in image ADU.
    sig=np.clip(fwhm/2.35482,.75,2.25)
    y,x=np.mgrid[-8:9,-8:9]
    xs=xy[:,0,None,None];ys=xy[:,1,None,None]
    i=np.rint(xs).astype(int)+x;j=np.rint(ys).astype(int)+y
    valid=(i>=0)&(j>=0)&(i<data.shape[1])&(j<data.shape[0])
    values=data[j.clip(0,data.shape[0]-1),i.clip(0,data.shape[1]-1)].astype(float)
    rr=(i-xs)**2+(j-ys)**2
    valid&=np.isfinite(values)&(values!=bad)&(rr<=64)
    model=np.exp(-rr/(2*sig**2))/(2*np.pi*sig**2)
    axis=(1,2)
    weights=np.where(valid,model-(model*valid).sum(axis=axis,keepdims=True)/valid.sum(axis=axis,keepdims=True).clip(1),0)
    denom=(weights*model).sum(axis=axis)
    ok=(valid.sum(axis=axis)>=140)&(denom>0)&~((rr<=4)&~valid).any(axis=axis)
    return np.divide((weights*np.where(valid,values,0)).sum(axis=axis),denom,
                       out=np.full(len(xy),np.nan),where=ok)

def run(out):
    hdr=[];results=[];positions=[]
    byid={r['Obs']:r for r in native()}
    for n in TARGETS:
        for j,(a,b) in enumerate(controls(n)):
            positions.append(dict(name=n,index=j,ra=a,dec=b,role='CONTROL' if j else 'TARGET'))
    for path in sorted((SRC/'stamps').glob('*')):
        tok=path.stem
        if tok not in byid or path.suffix not in ('.fits','.diff'):continue
        r=byid[tok];n=r['name']
        data,h=fits.getdata(path,header=True,memmap=False)
        need(h['OBSNAME']==tok and h['OBSID']==tok and h['FILTER']==r['F'] and
             h['SIS-OID'].endswith(':'+tok+path.suffix),'product mismatch '+tok)
        keys='MJD-OBS MJD-DFM0 MJDDFMOF MJD-DFM1 MJD-DFM2 MJD-DFM3 MJD-CAM EXPTIME MAGZPT ZPRMS ZPNPT DZP FLATFILE DARKFILE MASKFILE TEMPLATE WPDIR WPDATE DIFFIM PHOTNORM PSFMFWHM FWHM MAG5SIG SIS-OID'.split()
        xy=project(h,controls(n))
        expect=np.array([float(r[k])+h[c]-5280.5 for k,c in [('x','CRPIX1'),('y','CRPIX2')]])
        distance=float(np.linalg.norm(expect-xy[0]))
        skyerr=float(np.hypot(*(controls(n)[0]-[h['SIS-RA'],h['SIS-DEC']]))*3600)
        need(skyerr<.1 and np.isfinite(distance),'target coordinates')
        hrec=dict(name=n,obs=tok,file=path.name,sha256=sha(path),wcs_delta_pix=round(distance,5),
                  utc_source=h.comments['MJD-DFM0'] if 'MJD-DFM0' in h else '',**{k:h.get(k) for k in keys})
        hdr.append(hrec)
        if path.suffix!='.diff':continue
        need(h.get('DIFFIM')==tok+'.diff','diff image')
        good=distance<.25 and h.get('PHOTNORM')=='i' and 1<h.get('FWHM',0)<7
        flux=apertures(data,xy,h.get('FWHM',2.5),h.get('MASKVAL',-31415))
        scale=10**((23.9-h['MAGZPT'])/2.5)/h['EXPTIME']
        ctrl=flux[1:]*scale
        ok=int(np.isfinite(ctrl).sum())
        status='USABLE' if good and ok>=24 and mad(ctrl)>0 else 'FLAGGED'
        results.append(dict(name=n,obs=tok,band=r['F'],n_control=ok,status=status,
            scale=round(scale,10),target_check_ujy=round(float(flux[0]*scale),5) if np.isfinite(flux[0]) else None,
            control_median=round(float(np.nanmedian(ctrl)),6) if ok else None,
            control_mad=round(float(mad(ctrl)),6) if ok else None,
            **{'c%02d'%(j+1):round(float(v),6) if np.isfinite(v) else None for j,v in enumerate(ctrl)}))
    table(out/'image_headers.csv',hdr)
    table(out/'control_positions.csv',positions)
    table(out/'control_fluxes.csv',results)
    print('Processed cutouts',len(hdr),Counter(r['status'] for r in results),flush=True)

if __name__=='__main__':run(L/'work')
