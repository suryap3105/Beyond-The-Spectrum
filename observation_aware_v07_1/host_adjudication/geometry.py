from evidence.common import *
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
import astropy
from scipy.ndimage import label

def coord(a,b):
    a,b=float(a),float(b)
    need(0<=a<360 and -90<=b<=90,'invalid coordinates')
    return SkyCoord(a,b,unit=u.deg)

def offset(a,b,c,d):
    return round(float(coord(a,b).separation(coord(c,d)).arcsec),5)

def physical(theta,z):
    need(z>0 and theta>=0,'distance')
    return round(float(Planck18.angular_diameter_distance(z).to_value(u.kpc)*np.radians(theta/3600)),4)

@lru_cache(None)
def image(n):
    path=ROOT/'acquisition/public'/(n+'.fits')
    with fits.open(path,memmap=False) as f:
        h=f[0].header
        a=np.array(f[0].data,dtype=float).squeeze()
        w=WCS(h).celestial
    need(w.has_celestial and a.ndim==2,'missing WCS')
    yy,xx=np.indices(a.shape)
    outer=np.hypot(xx-a.shape[1]/2,yy-a.shape[0]/2)>.40*min(a.shape)
    med=np.nanmedian(a[outer])
    noise=1.4826*np.nanmedian(abs(a[outer]-med))
    need(noise>0,n+' image scale')
    return w,(a-med)/noise,h.get('SURVEY','UNKNOWN')

def observe(n,ra,dec,host_ra,host_dec):
    w,a,survey=image(n)
    x,y=map(float,w.world_to_pixel(coord(ra,dec)))
    xh,yh=map(float,w.world_to_pixel(coord(host_ra,host_dec)))
    ny,nx=a.shape
    need(0<=x<nx and 0<=y<ny,'event outside field')
    scale=float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600)
    yy,xx=np.indices(a.shape)
    event=np.hypot(xx-x,yy-y)*scale<=2
    level=float(np.nanmedian(a[event]))
    rec=dict(image_source='acquisition/public/'+n+'.fits',survey=survey,x=round(x,3),y=round(y,3),
         centre_x=round(xh,3) if np.isfinite(xh) else None,centre_y=round(yh,3) if np.isfinite(yh) else None,
         arcsec_pixel=round(scale,5),event_aperture_MAD=round(level,3) if np.isfinite(level) else None,
         registration='header WCS only',major_sigma_arcsec=None,minor_sigma_arcsec=None,
         orientation_pixel_deg=None,extent_status='OUTSIDE_FIELD',association='PENDING')
    if not (0<=xh<nx and 0<=yh<ny):return rec
    radial=np.hypot(xx-xh,yy-yh)*scale
    group,_=label((a>3)&(radial<=30))
    ids=group[(radial<=3)&(group>0)]
    rec['extent_status']='INSUFFICIENT_PIXELS'
    if not len(ids):return rec
    mask=group==np.bincount(ids).argmax()
    if mask.sum()<7:return rec
    matrix=np.cov([xx[mask],yy[mask]],aweights=a[mask],ddof=0)
    values,vectors=np.linalg.eigh(matrix)
    minor,major=np.sqrt(np.maximum(values,0))*scale
    rec.update(major_sigma_arcsec=round(major,3),minor_sigma_arcsec=round(minor,3),
       orientation_pixel_deg=round(np.degrees(np.arctan2(*vectors[::-1,1]))%180,3),
       extent_status='APERTURE_TRUNCATED' if radial[mask].max()>29 else 'IMAGE_MOMENT_ONLY')
    return rec
