"""Physics consistency checks, epoch/identity audits, and descriptive diagnostics."""
from extend_features import data,prepare,one,EMPTY
from extend_ia import ia_grid
from extend_spectra import library,likelihood
from extend_sample import sky,cKDTree
from extend_model import OUT,OLD,objects,np,pd,threadpool_limits
from physics import tables,salt_flux,dl
from sklearn.metrics import roc_auc_score
import json

def test_grid():
    tab=tables()[0]
    errs=[]
    for z in [.015,.04,.10]:
        for x1,c in [(-1.,.05),(0.,.1),(1.,.3)]:
            dm=25.+5*np.log10(dl(z)/3.085677581491367e24)
            amp=10**(.4*(10.635+.14*x1-3.1*c-dm+19.3))
            a=np.array([[day*(1+z),b,amp*salt_flux(tab,b,z,day,x1,c),250.] for b in [0,1] for day in np.arange(-14.,49.,2.)])
            peak=a[:,2].max()
            a[:,2]/=peak
            fit=ia_grid(tab,0.,x1,c,z,a)
            center=fit[40]
            errs.append(abs(center[1]-2.5*np.log10(peak)+19.3))
            assert center[-1]<1e-6
    assert max(errs)<1e-8
    print('SALT2 nine noiseless absolute magnitude recoveries, max error',max(errs),flush=True)
    flux,g=library()
    # Matched model comparison at identical redshift, timing, stretch and colour.
    raw=flux[g=='IIb',5]
    erased=flux[g=='IIb_flat',5]
    assert len(raw)==len(erased)==12
    t=np.arange(86,136,2)
    difference=np.sqrt(np.mean((raw[:,:,t]-erased[:,:,t])**2,axis=(1,2)))
    assert np.min(difference)>0 and np.isfinite(flux).all()
    print('Fractional peak RMS change from spectral flattening',np.quantile(difference,[0,.5,1]),flush=True)
    return dict(max_mag_error=max(errs),median_line_rms=np.median(difference))

def verify():
    stats=test_grid()
    p,c,f=data()
    _,tr,l=objects()
    assert p.index.is_unique and tr.oid.is_unique
    assert not set(tr.oid)&set(l.oid)
    dist=cKDTree(sky(l)).query(sky(tr))[0]*206264.806
    assert dist.min()>10
    print('Nearest training and evaluation objects, arcsec',min(dist),flush=True)
    stats.update(training=len(tr),later=len(l),min_arcsec=dist.min(),training_IIb=int(tr.label.eq('SN IIb').sum()))
    for k,obs in f.items():
        assert len(prepare(c[k],obs))==len(obs)
    x=pd.read_parquet(OUT/'physical_base_fixed.parquet')
    r=pd.read_csv(OLD/'results.csv',index_col='parent')
    a=pd.read_parquet(OUT/'forced.parquet')
    records=[]
    for tag in ['IIb','Ia']:
        for name,sel in [('later',l.y>=0),('queue',r.panel_queue.loc[l.index])]:
            use=l.index[sel&(l.species.eq(tag)|l.y.eq(1))]
            for feature in (['sed_IIb_preference','sed_line_contrast','cool_gain'] if tag=='IIb' else ['sed_Ia_preference','sed_shoulder','ia_closure_0.4']):
                val=x.loc[use,feature]
                if feature.startswith('ia_closure'):val=-val
                records.append(dict(task=tag,population=name,signal=feature,auc=roc_auc_score(l.loc[use].species.eq(tag),val)))
    df=pd.DataFrame(records)
    df.to_csv(OUT/'physics_signals.csv',index=False)
    print(df.round(4).to_string(index=False))
    stats['supplemental']=int(a.parent.isin(l.index).sum())
    stats['available']=a[a.parent.isin(l.index)].parent.nunique()
    (OUT/'physical_checks.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):verify()

