"""Build model-only response tables, independent of any observed event."""
import os, sys, hashlib, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'deps'))
os.environ['SNCOSMO_DATA_DIR']=str(HERE/'assets')
BANDS=('ztfg','ztfr','atlasc','atlaso')
PATH=HERE/'response.npz'


def diffusion():
    # Exact exponential propagation for piecewise constant Ni/Co power in t^2.
    # Midpoint heating, 0.025 day steps. Returns erg/s per solar mass of Ni.
    td=np.arange(1.,121.01,.25)
    lum=np.zeros((len(td),801))
    state=np.zeros(len(td))
    for i in range(1,8001):
        t=(i-.5)/40
        q=1.98847e33*(3.22e10*np.exp(-t/8.8)+6.8e9*np.exp(-t/111.3))
        state+=-np.expm1(-2*t/40/td**2)*(q-state)
        if i%10==0:
            lum[:,i//10]=state
    return lum


def build():
    import sncosmo as sn
    from sncosmo.utils import integration_grid
    from threadpoolctl import threadpool_limits
    source=sn.get_source('salt2',version='T23')
    zgrid=np.arange(101)/200
    phase=np.arange(-20.,50.01,.5)
    colour=np.arange(-10,21)/20
    grid=np.empty((4,101,31,2,len(phase)))
    # Tabulate F_nu per (R/d_L)^2/(1+z)^-4 using T_obs=T_rest/(1+z).
    temp=np.exp(np.linspace(np.log(800.),np.log(200000.),2501))
    bb=np.empty((4,len(temp)))
    with threadpool_limits(limits=1):
        for b,name in enumerate(BANDS):
            band=sn.get_bandpass(name)
            w,dw=integration_grid(band.minwave(),band.maxwave(),5.)
            weight=band(w)/w
            weight/=weight.sum()
            nu=2.99792458e18/w
            bb[b]=(2*np.pi*6.62607015e-27*nu**3/2.99792458e10**2/
                   np.expm1(4.799243073e-11*nu/temp[:,None]))@weight/1e-29
            for j,z in enumerate(zgrid):
                wave=w/(1+z)
                assert wave.min()>=source.minwave() and wave.max()<=source.maxwave()
                m0=source._model['M0'](phase,wave)
                m1=source._model['M1'](phase,wave)
                chrom=10**(-.4*colour[:,None]*source.colorlaw(wave))
                # Photon-counting band average F_lambda -> F_nu, microJy, per x0.
                a=chrom*(weight*w**2/2.99792458e18/(1+z)*1e29)
                grid[b,j,:,0]=a@m0.T
                grid[b,j,:,1]=a@m1.T
            print(name,band.wave_eff,flush=True)
    np.savez(PATH,salt=grid,bb=bb,heat=diffusion())
    files=[p for p in (HERE/'assets').rglob('*') if p.is_file() and not p.name.startswith('.')]+[PATH]
    manifest={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (HERE/'response.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    build()
