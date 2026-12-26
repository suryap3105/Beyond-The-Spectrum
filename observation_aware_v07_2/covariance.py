"""Nightly estimates, spatial controls and shared-error propagation."""
from common import *

def control_correlation(x):
    # Each matched blank-sky position supplies one vector over the exposures.
    # Center by aperture median in each exposure, clip only control residuals.
    center=np.nanmedian(x,axis=1)[:,None]
    spread=1.4826*np.nanmedian(abs(x-center),axis=1)[:,None]
    need(np.all(spread>0),'control scatter')
    z=np.clip((x-center)/spread,-4,4)
    z=np.where(np.isfinite(z),z,0.)
    z-=z.mean(axis=1,keepdims=True)
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    corr=z@z.T
    # Oracle approximating shrinkage applied to the standardized spatial samples.
    p,m=x.shape
    tr2=float((corr**2).sum())
    intensity=1. if tr2<=p+1e-10 else min(1.,((1-2/p)*tr2+p**2)/((m+1-2/p)*(tr2-p)))
    return corr,(1-intensity)*corr+intensity*np.eye(p),float(intensity)

def common_terms(ids,errors):
    ids=np.array(ids)
    need(all(ids),'missing shared group')
    return (ids[:,None]==ids[None,:])*np.outer(errors,errors)

def timeseries(t,y,sig):
    t,y,sig=map(np.asarray,(t,y,sig))
    day=np.floor(t).astype(int)
    days=np.unique(day)
    B=(days[:,None]==day[None,:])/sig**2
    B/=B.sum(axis=1,keepdims=True)
    mean=B@y
    err=(B**2@sig**2)**.5
    daily=np.maximum(1.,np.array([np.sum(((y[day==d]-m)/sig[day==d])**2)/max(1,(day==d).sum()-1)
                                for m,d in zip(mean,days)]))
    return B,B@t,mean,err*np.sqrt(daily)

def offevent(raw,clock):
    store=defaultdict(list)
    for r in raw:
        n=r['name'];t=float(r['MJD'])-TARGETS[n]
        if r['flags'] or clock[r['Obs']]['clock_status'] in ('UNMATCHED','DISPUTED'):continue
        epoch='early' if -220<=t<-20 else 'late' if 500<=t<700 else None
        if epoch:
            store[n,r['F'],r['Obs'][:3],epoch].append((float(r['MJD']),float(r['uJy']),float(r['duJy'])))
    result={}
    for k,group in sorted(store.items()):
        B,t,y,e=timeseries(*np.array(group).T)
        center=float(np.median(y))
        sigma=float(max(mad(y),np.median(e))*1.2533/np.sqrt(len(y)))
        n,b,cam,period=k
        result[k]=dict(name=n,band=b,camera=cam,period=period,rows=len(group),days=len(t),median_ujy=center,
              median_error_ujy=sigma,scatter_ujy=float(mad(y)),robust_standardized_scatter=float(mad((y-center)/e)))
    return result

def solve_band(n,b,records,controls,headers,base,field):
    ids=[r['Obs'] for r in records]
    x=np.array([[float(controls[t]['c%02d'%j] or 'nan') for j in range(1,33)] for t in ids])
    reg=[headers[t]['WPDIR'] for t in ids]
    flat=[headers[t]['FLATFILE'] for t in ids]
    cameras=[t[:3] for t in ids]
    zperr=np.array([float(headers[t]['ZPRMS']) for t in ids])
    need(np.all(np.isfinite(zperr)) and np.all(zperr>=0),'invalid ZPRMS')
    raw=np.array([float(r['uJy']) for r in records])
    sig=np.array([float(r['duJy']) for r in records])
    tm=np.array([float(r['mid']) for r in records])
    B,time,flux,err=timeseries(tm,raw,sig)
    day=np.floor(tm)
    bg=np.array([base[n,b,c,'early']['median_ujy'] for c in cameras])
    late=np.array([base.get((n,b,c,'late'),base[n,b,c,'early'])['median_ujy'] for c in cameras])
    bge=np.array([base[n,b,c,'early']['median_error_ujy'] for c in cameras])
    late_err=np.array([base.get((n,b,c,'late'),base[n,b,c,'early'])['median_error_ujy'] for c in cameras])
    level=np.nanmedian(x,axis=1)
    madx=1.4826*np.nanmedian(abs(x-level[:,None]),axis=1)
    # Anchor the control amplitudes to a common native scale, without shrinking quoted errors.
    conversion=np.median(madx/sig)
    need(conversion>0,'ADU to flux diagnostic scale')
    emp=np.maximum(sig,madx/conversion)
    empirical,corr,shrink=control_correlation(x)
    # Map one calibration perturbation per flat and one baseline error per camera.
    # Flat path and wallpaper directory are risk groups, not verified byte identities.
    # Use daily flux as a plug-in scale for stress propagation only.
    dayflux=flux-B@bg
    pilot=np.maximum(dayflux[np.searchsorted(np.unique(day),day)],0.)
    scale=.4*np.log(10)*pilot*zperr
    native= np.diag(err**2)
    add=np.diag(np.maximum(0,err**2-(B**2@sig**2)))
    sky=B@(np.outer(emp,emp)*corr)@B.T+add
    sky+=np.diag(np.maximum(0.,err**2-np.diag(sky)))
    baseline=B@common_terms(cameras,bge)@B.T
    late_cov=B@common_terms(cameras,late_err)@B.T
    zp=B@common_terms(flat,scale)@B.T
    # The field-star stress replaces the ZPRMS stress. It is not stacked
    # on top of it and cannot authorize re-scaling the original photometry.
    jac=.4*np.log(10)*pilot
    star=(common_terms(flat,jac*field['flat_sigma_mag'])+
          common_terms(day,jac*field['night_extra_mag'])+
          np.diag((jac*field['exposure_extra_mag'])**2))
    field_cov=B@star@B.T
    # An alternative stress at the full reported star scatter across a wallpaper family.
    # Missing metadata cannot justify separate batches. Stress full commonality within
    # this target and band, leaving the archived identifiers untouched.
    ref=B@(common_terms(reg,scale) if all(reg) else np.outer(scale,scale))@B.T
    local=B@(level/conversion)
    # Withhold each control once when estimating the field median. Do not
    # use the SN or the evaluated position to estimate its own subtraction.
    residual=np.column_stack([x[:,j]-np.nanmedian(np.delete(x,j,axis=1),axis=1) for j in range(32)])
    absolute=np.nanmedian(abs(x)/sig[:,None])
    centered=np.nanmedian(abs(residual)/sig[:,None])
    solutions={
      'native':(flux,native),
      'controls':(dayflux,sky+baseline),
      'field_star_stress':(dayflux,sky+baseline+field_cov),
      'flat_stress':(dayflux,sky+baseline+zp),
      'wallpaper_stress':(dayflux,sky+baseline+ref),
      'offset_stress':(dayflux-local,sky+baseline+zp),
      'late_baseline_stress':(flux-B@late,sky+late_cov+zp),
      'double_error_stress':(dayflux,4*(sky+baseline+zp))}
    for label,(y,C) in solutions.items():
        need(np.allclose(C,C.T) and np.linalg.eigvalsh(C).min()>0,'nonpositive covariance '+label)
    def med(pair):
        a=np.triu(pair,k=1)
        return round(float(np.median(empirical[a])),5) if np.any(a) else None
    same=np.equal.outer(flat,flat)
    shared=np.equal.outer(reg,reg)
    target=np.array([float(controls[t]['target_check_ujy'] or 'nan') for t in ids])
    ok=np.isfinite(target)
    summary=dict(name=n,band=b,exposures=len(ids),days=len(time),flat_paths=len(set(flat)),wallpaper_paths=len(set(reg)-{''}),
        unknown_wallpaper=reg.count(''),wallpaper_stress='BY_DIRECTORY' if all(reg) else 'FULL_BAND',
        sample_positions=x.shape[1],shrinkage=round(shrink,6),paired_target_n=int(ok.sum()),
        heldout_offset_loss_ratio=round(float(centered/absolute),5),
        target_flux_correlation=round(float(np.corrcoef(raw[ok],target[ok])[0,1]),5) if ok.sum()>3 else None,
        control_scale_ratio=round(float(conversion),5),same_flat_median_raw_r=med(same),other_flat_median_raw_r=med(~same),
        same_wallpaper_median_raw_r=med(shared & np.outer(np.array(reg)!='',np.array(reg)!='')),
        other_wallpaper_median_raw_r=med(~shared & np.outer(np.array(reg)!='',np.array(reg)!='')),
        common_error_ratio=round(float(np.median(np.sqrt(np.diag(sky+baseline))/err)),4),
        field_stress_ratio=round(float(np.median(np.sqrt(np.diag(sky+baseline+field_cov))/err)),4),
        flat_stress_ratio=round(float(np.median(np.sqrt(np.diag(sky+baseline+zp))/err)),4),
        late_available_cameras='|'.join(sorted(c for c in set(cameras) if (n,b,c,'late') in base)))
    combined=[]
    for i,t in enumerate(time):
        sub=B[i]>0
        combined.append(dict(name=n,band=b,mid_mjd_utc=round(float(t),9),day=int(t),n=int(sub.sum()),
           obs='|'.join(ids[j] for j in np.where(sub)[0]),raw_flux=flux[i],native_sigma=err[i],early_subtracted=dayflux[i],
           control_offset=local[i],shared_sigma=np.sqrt(sky[i,i]+baseline[i,i]),flat_stress_sigma=np.sqrt(sky[i,i]+baseline[i,i]+zp[i,i]),
           field_stress_sigma=np.sqrt(sky[i,i]+baseline[i,i]+field_cov[i,i]),late_subtracted=(flux-B@late)[i]))
    factors=[]
    for path in sorted(set(flat)):
        g=B@(scale*(np.asarray(flat)==path))
        q=B@(jac*field['flat_sigma_mag']*(np.asarray(flat)==path))
        for day_,value,star_value in zip(time,g,q):
            if value or star_value:
                factors.append(dict(name=n,band=b,day=int(day_),path=path,stress_ujy=float(value),field_ujy=float(star_value)))
    return time,solutions,summary,combined,factors
