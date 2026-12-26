import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from clocks import clock_join,spectral
from covariance import offevent,solve_band
from models import model_grid,phases
from predictive import audit
from stars import field_calibration
from provenance import register
import itertools

def analyze(out):
    clock=clock_join(out)
    spectra=spectral(out)
    index={r['obs']:r for r in clock}
    raw=native()
    base=offevent(raw,index)
    table(out/'background.csv',list(base.values()))
    header={r['obs']:r for r in rows(out/'image_headers.csv') if r['file'].endswith('.diff')}
    controls={r['obs']:r for r in rows(out/'control_fluxes.csv')}
    fits=[];summary=[];daily=[];cov=[];account=[];admitted=defaultdict(list);factors=[]
    for r in raw:
        if not window(r):continue
        t=r['Obs']; h=header.get(t,{});c=controls.get(t,{})
        status='INCLUDED'
        if r['flags']:status='ORIGINAL_QC'
        elif not index[t]['fit_eligible']:status='CLOCK_UNVERIFIED'
        elif not h:status='NO_DIFFERENCE_IMAGE'
        elif c.get('status')!='USABLE':status='CONTROL_QC'
        elif not h['FLATFILE'] or not h['ZPRMS']:status='NO_FLAT_METADATA'
        if status=='INCLUDED':
            admitted[r['name'],r['F']].append(dict(r,mid=index[t]['midpoint_utc_mjd']))
        account.append(dict(name=r['name'],obs=t,filter=r['F'],status=status,clock=index[t]['clock_status'],
                mid_mjd_utc=index[t]['midpoint_utc_mjd'],native_flags=r['flags'],control_status=c.get('status'),
                wcs_delta=h.get('wcs_delta_pix'),camera=t[:3],template=h.get('TEMPLATE'),reference_directory=h.get('WPDIR'),
                flat=h.get('FLATFILE'),dark=h.get('DARKFILE'),mask=h.get('MASKFILE'),independent='UNKNOWN'))
    table(out/'event_accounting.csv',account)
    register(out)
    print('Fit population',Counter(r['status'] for r in account),flush=True)
    edges=[]
    for kind in ['flat','dark','mask','reference_directory','template']:
        assets=defaultdict(list)
        for r in account:
            if r[kind]:assets[r[kind]].append(r)
        for asset,rr in sorted(assets.items()):
            names=sorted({r['name'] for r in rr})
            edges.append(dict(kind=kind,path=asset,targets='|'.join(names),n_targets=len(names),n_rows=len(rr),
              included=sum(r['status']=='INCLUDED' for r in rr),cross_event=len(names)>1,
              file_content_verified=False,status='SAME_RECORDED_PATH',obs='|'.join(sorted(r['obs'] for r in rr))))
    table(out/'shared_paths.csv',edges)
    links=[]
    for a,b in itertools.combinations(sorted(TARGETS),2):
        for k in ['flat','dark','mask','reference_directory','template']:
            shared=[e['path'] for e in edges if e['kind']==k and all(n in e['targets'].split('|') for n in [a,b])]
            links.append(dict(first=a,second=b,relation=k,n_paths=len(shared),paths='|'.join(shared),
                connection='REVIEW_SHARED_PATH' if shared else 'UNRESOLVED',independence='UNKNOWN',allow_cross_window=False))
    table(out/'cross_event.csv',links)
    predictions=[];diagnoses=[]
    fields=field_calibration(out,admitted,header)
    for (n,b),group in sorted(admitted.items()):
        group.sort(key=lambda r:r['mid'])
        time,solutions,summ,combined,local_factors=solve_band(n,b,group,controls,header,base,fields[n,b])
        factors.extend(local_factors)
        summary.append(summ);daily.extend(combined)
        held,diagnosis=audit(n,b,time,*solutions['controls'])
        predictions.extend(held)
        if diagnosis:diagnoses.append(diagnosis)
        for variant,(y,C) in solutions.items():
            for i,j in zip(*np.triu_indices(len(time))):
                cov.append(dict(name=n,band=b,scenario=variant,day_a=int(time[i]),day_b=int(time[j]),covariance_ujy2=round(float(C[i,j]),10)))
        fits.extend(model_grid(n,b,time,solutions,TARGETS[n]))
        print(n,b,summ['exposures'],summ['days'],summ['common_error_ratio'],summ['flat_stress_ratio'],summ['target_flux_correlation'],flush=True)
    table(out/'heldout_nights.csv',predictions)
    table(out/'predictive_check.csv',diagnoses)
    table(out/'flat_loadings.csv',factors)
    cross=[]
    for a,b in itertools.combinations(factors,2):
        if a['name']!=b['name'] and a['path']==b['path']:
            cross.append(dict(first=a['name'],band_a=a['band'],day_a=a['day'],second=b['name'],
                band_b=b['band'],day_b=b['day'],shared_flat=a['path'],stress_covariance_ujy2=a['stress_ujy']*b['stress_ujy'],
                field_covariance_ujy2=a['field_ujy']*b['field_ujy']))
    table(out/'cross_event_flat_stress.csv',cross)
    table(out/'daily.csv',daily)
    table(out/'covariance.csv',cov)
    table(out/'control_summary.csv',summary)
    table(out/'fits.csv',fits)
    summary_phase=phases(out,fits,spectra)
    summary=dict(qualification='WITHHELD',eligible=0,independent_components=None,model_evaluation=False,
        original_measurements=len(clock),event_accounting=Counter(e['status'] for e in account),
        event_covered=sum(r['clock']=='HEADER_VERIFIED' for r in account),
        diff_images=len(header),control_positions=32,shared=Counter(r['kind'] for r in edges if r['cross_event']),
        exposures_with_wallpaper_path=sum(bool(r['reference_directory']) for r in account),daily_bins=len(daily),
        comparison_images=sum(r['images'] for r in fields.values()),absolute_calibration_verified=False,
        trials=len(fits),fit_status=Counter(r['status'] for r in fits),reference_bytes_verified=0)
    save(out/'decision.json',summary)
    print('Phase sensitivity',[(r['instrument'],r['early_rest_days'],r['late_rest_days'],r['status']) for r in summary_phase
          if r['scope']=='all_stresses' and r['band']=='o'],flush=True)

if __name__=='__main__':analyze(L/'work')
