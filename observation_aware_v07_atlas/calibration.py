"""Match EFOSC2 data, uncertainty planes and observing metadata to the archived text."""
import numpy as np
from astropy.io import fits
from evidence import F, O, RAW, rows, table, require, mjd
from lines import array, ZKEY, smooth, feature, OPTICAL
from photometry import separation


def match(data, h, r):
    x, y = array(r)
    require(data.shape == (4, 1, len(x)) and h['OBJECT'] == 'AT'+r['name'], 'FITS identity')
    require(h['BANDID1'].startswith('spectrum -') and h['BANDID4'].startswith('sigma -'),
            'unexpected plane labels')
    require('units=angstroms' in h['WAT1_001'] and 'wtype=linear' in h['WAT1_001']
            and h['BUNIT'] == 'erg/cm2/s/Angstrom', 'missing or incompatible units')
    t = mjd(h['DATE-OBS'])
    dt = (t-mjd(r['date_listed']))*86400
    dh = (t-float(h['MJD-OBS']))*86400
    require(abs(dt)<1 and abs(dh)<.01 and h['EXPTIME']>0, 'epoch conflict')
    if r['jd']:
        require(abs(t-(float(r['jd'])-2400000.5))*86400 < 1,'archive JD conflict')
    wave = h['CRVAL1']+(np.arange(len(x))+1-h['CRPIX1'])*h['CD1_1']
    flux = data[0,0].astype(float)
    sigma = data[3,0].astype(float)
    require(np.allclose(wave,x,atol=1e-6,rtol=0) and np.allclose(flux,y,atol=0,rtol=1e-5),
            'FITS grid or flux mismatch')
    valid = np.isfinite(sigma) & (sigma>0)
    delta = np.divide(abs(flux-y),abs(y),where=y!=0,out=np.zeros_like(y))
    info = dict(object=h['OBJECT'],archive=h['ARCFILE'],date_obs=h['DATE-OBS'],mjd=h['MJD-OBS'],
                duration_s=h['EXPTIME'],header_delta_s=round(dh,6),listing_delta_s=round(dt,6),
                flux_unit=h['BUNIT'],wavelength_unit='Angstrom',archive_unit=r['wavelength_unit'],
                extraction=h['BANDID1'],uncertainty=h['BANDID4'],samples=len(x),valid_sigma=int(valid.sum()),
                max_grid_delta_A=float(abs(x-wave).max()),max_fractional_flux_delta=float(delta.max()),
                median_pixel_flux_over_sigma=round(float(np.median(flux[valid]/sigma[valid])),4) if valid.any() else '',
                phase_approved=False)
    return info, zip(wave,flux,sigma,valid)


def sensitivity(r, z, pixels):
    """Conditional noise stress test. No reclassification or likelihood interpretation."""
    wave, flux, sigma, ok = map(np.asarray,zip(*pixels))
    require(ok.all(),'cannot perturb with invalid sigma')
    seed=70000+int(r['spec_id'])
    rng=np.random.default_rng(seed)
    n=256
    result=[]
    for scale in (1,2):
        speeds={line:[] for line in OPTICAL if line.startswith('He')}
        jointly=0
        for _ in range(n):
            sy=smooth(wave,flux+scale*sigma*rng.standard_normal(len(flux)),z,18)
            successes=0
            for line,values in speeds.items():
                f=feature(wave,sy,z,line,OPTICAL[line])
                if f['status']=='interior':
                    values.append(f['speed_kms'])
                    successes+=1
            jointly+=successes==3
        for line,v in speeds.items():
            lo,mid,hi=np.round(np.percentile(v,[16,50,84]),1) if v else ('','','')
            result.append(dict(name=r['name'],spec_id=r['spec_id'],z=z,line=line,noise_factor=scale,
                               seed=seed,trials=n,interior=len(v),all_three_interior=jointly,
                               p16_kms=lo,median_kms=mid,p84_kms=hi,identified=False))
    return result


def build(out):
    spectra=rows(O/'spectra.csv')
    cat={r['TNS Name']:r for r in rows(F/'inputs/ATLAS100_catalog.csv')}
    checks, pixels, stresses = [], [], []
    for path in sorted(RAW.glob('*.fits')):
        name = path.name.split('_')[1]
        r, = [r for r in spectra if r['name']==name and r['instrument']=='EFOSC2-NTT']
        c = cat[name]
        with fits.open(path,memmap=False) as hdus:
            hdus.verify('exception')
            h=hdus[0].header
            info,pairs=match(hdus[0].data,h,r)
            pairs=list(pairs)
            stresses.extend(sensitivity(r,float(c[ZKEY]),pairs))
            offset=separation(h['RA'],h['DEC'],float(c['RA (degrees)']),float(c['Dec (degrees)']))
            checks.append(dict(name=name,spec_id=r['spec_id'],file=path.name,pointing_offset_arcsec=round(offset,4),**info))
            for i,(x,f,e,ok) in enumerate(pairs,1):
                pixels.append(dict(name=name,spec_id=r['spec_id'],pixel_1based=i,wavelength_A=x,
                                   flux=f,sigma=e,valid=bool(ok)))
    require(len(checks)==5 and len({r['spec_id'] for r in checks})==5,'FITS coverage')
    table(out/'fits_checks.csv',checks)
    table(out/'fits_sigma.csv',pixels)
    table(out/'noise_stress.csv',stresses)
