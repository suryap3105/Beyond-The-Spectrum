"""Read SFD calibration using the same projection and factor as the earlier parent pipeline."""
from pathlib import Path
import hashlib,requests,io,json,time,sys
import numpy as np,pandas as pd
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
S=Path(__file__).resolve().parent/'sources'
def calibrate(x):
    c=SkyCoord(x.ra.to_numpy(),x.dec.to_numpy(),unit='deg').galactic
    out=np.full(len(x),np.nan)
    for mask,name in [(c.b.deg>=0,'ngp'),(c.b.deg<0,'sgp')]:
        if not mask.any():continue
        with fits.open(S/(name+'.fits')) as h:
            a,b=WCS(h[0].header).all_world2pix(c.l.deg[mask],c.b.deg[mask],0)
            out[mask]=.86*map_coordinates(h[0].data.astype('f4'),[b,a],order=1,mode='nearest')
    if not np.isfinite(out).all():raise ValueError("Bad dust lookup")
    return out
def main():
    base="https://raw.githubusercontent.com/kbarbary/sfddata/master/SFD_dust_4096_"
    for part in ['ngp','sgp']:
        p=S/(part+'.fits')
        if p.exists():continue
        url=base+part+'.fits'
        for i in range(3):
            try:
                r=requests.get(url,timeout=(20,110));r.raise_for_status()
                with fits.open(io.BytesIO(r.content)) as h:
                    assert h[0].data.shape==(4096,4096)
                    h.verify('exception')
                p.write_bytes(r.content)
                print(part,len(r.content),hashlib.sha256(r.content).hexdigest(),flush=True)
                break
            except Exception as e:
                print(str(e)[:110])
                if i==2:raise
                time.sleep(3)
if __name__=='__main__':main()
