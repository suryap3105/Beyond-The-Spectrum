import io,zipfile
import numpy as np
from evidence.common import *
from .blind import mapping,scan

def check_grid(a,unit):
    need(unit=='Angstrom' and len(a)>5 and a.ndim==2 and a.shape[1]>=2,'wavelength contract')
    need(np.isfinite(a[:,:2]).all() and np.all(np.diff(a[:,0])>0),'spectrum grid')

def form(pid):
    return dict(review_id='',reviewer_id='',packet_id=pid,conflict_declaration='',previous_exposure_declaration='',
        classification='',confidence='',features={n:dict(detected=None,alternative_identification=None,quality='')
        for n in config('spectral_review')['features']},hydrogen_evidence='',host_contamination='',
        atmospheric_contamination='',phase_sufficient=None,abstention_reason='',rationale='')

def arrays(n):
    old={r['parent']:r for r in rows(V/'spectroscopy/reports/curator.csv')}
    if n in old:
        r=old[n]
        q,=[s for s in rows(V/'spectroscopy/quality/inventory.csv') if s['spectrum_id']==r['spectrum']]
        p=V/'spectroscopy/packets'/(r['packet_id']+'.zip')
        need(sha(p)==r['packet_hash'],'inherited packet')
        with zipfile.ZipFile(p) as z:
            a=np.loadtxt(io.BytesIO(z.read('spectrum.csv')),skiprows=1,delimiter=',')
        yield a,dict(instrument=q['instrument'],grating=q['resolution'],unit=q['wavelength_unit'],
            medium='UNKNOWN',flux_unit=q['flux_unit'],redshift=q['alternatives'],redshift_source='archived alternatives',
            phase='UNKNOWN',uncertainty='unavailable',original_sha256=q['sha256'],inherited_array_hash=r['spectrum_hash'],auxiliary_flags='UNKNOWN',
            extraction='unverified',gaps=q['gaps_after'])
        return
    sigmas=[float(x['sigma']) for x in rows(T/'fits_sigma.csv') if x['name']==n]
    for r in rows(O/'spectra.csv'):
        if r['name']!=n:continue
        with zipfile.ZipFile(F/'inputs'/r['archive_file']) as z:
            b=z.read(r['member'])
        need(digest(b)==r['hash'],'spectrum member hash')
        a=np.loadtxt(io.BytesIO(b))
        g,=[x for x in rows(T/'grid_audit.csv') if x['spec_id']==r['spec_id']]
        phase=[x for x in rows(O/'phase_sensitivity.csv') if x['spec_id']==r['spec_id'] and x['band']=='o']
        unit=g['unit'];flux='UNKNOWN';err='unverified auxiliary column' if a.shape[1]>2 else 'unavailable'
        fits_hash=None
        if sigmas:
            check,=[x for x in rows(T/'fits_checks.csv') if x['name']==n]
            fits_hash=sha(A/'raw'/check['file'])
            a=np.column_stack([a,sigmas])
            unit=check['wavelength_unit'];flux=check['flux_unit'];err='column 3 native sigma'
        yield a,dict(instrument=g['instrument'],grating='UNKNOWN',unit=unit,medium=g['medium'],flux_unit=flux,
            redshift=g['z'],redshift_source='catalogue host when available, else object',alternative_z=[g['archive_z'],g['object_z']],
            phase=[dict(band='orange',provisional=True,error_factor=x['error_factor'],days=[x['min_rest_days'],x['max_rest_days']]) for x in phase],
            uncertainty=err,original_sha256=r['hash'],fits_sha256=fits_hash,auxiliary_flags=g['invalid_aux'],
            extraction='unverified',gaps=g['gaps_observed'])

def build(out):
    packets=[]
    for n,pid in sorted(mapping().items(),key=lambda i:i[1]):
        blobs={};metadata=[]
        for i,(a,meta) in enumerate(arrays(n),1):
            check_grid(a,meta['unit'])
            filename=f'array_{i}.csv'
            b=io.BytesIO()
            np.savetxt(b,a,delimiter=',',fmt='%.17g')
            blobs[filename]=b.getvalue()
            np.testing.assert_equal(a,np.loadtxt(io.BytesIO(blobs[filename]),delimiter=','))
            metadata.append(dict(**meta,file=filename,columns=a.shape[1],samples=len(a),array_sha256=digest(blobs[filename])))
        need(metadata,'no spectra')
        info=dict(packet_id=pid,masked_parent_id=pid,arrays=metadata,
             column_order='wavelength, unsmoothed flux, optional auxiliary column',
             atmospheric_correction='unverified',host_subtraction='unverified',
             questions=['Assess the features and competing interpretations.','Is hydrogen present?',
             'Can the phase, host light or atmosphere change the result?','Declare prior recognition and conflicts. Abstain if unresolved.'])
        blobs['manifest.json']=encode(info).encode()
        blobs['form.json']=encode(form(pid)).encode()
        p=out/'reader_packets'/(pid+'.zip')
        p.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(p,'w') as z:
            for k,v in sorted(blobs.items()):
                z.writestr(zipfile.ZipInfo(k),v)
        scan(p)
        packets.append(dict(packet_id=pid,sha256=sha(p),spectra=len(metadata),initial_reads_required=2,
                             responses=0,review_status='PENDING',authorization='WITHHELD'))
    need(len(packets)==16 and sum(r['spectra'] for r in packets)==20,'packet count')
    table(out/'spectroscopy/packets.csv',packets)
    return packets
