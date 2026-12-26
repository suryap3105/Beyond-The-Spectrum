from base import *
from scipy.integrate import quad
from scipy.stats import binomtest,truncnorm
import math,platform
from importlib.metadata import version

def sky_test(a,g):
    # Independent haversine and position-angle computation, with no class info.
    pos=a.set_index('idx')
    t=np.radians(g.idx.map(pos.dec).to_numpy())
    r=np.radians(g.idx.map(pos.ra).to_numpy())
    tg=np.radians(g.dec.to_numpy())
    rg=np.radians(g.ra.to_numpy())
    h=np.sin((t-tg)/2)**2+np.cos(t)*np.cos(tg)*np.sin((r-rg)/2)**2
    sep=3600*np.degrees(2*np.arcsin(np.sqrt(h)))
    theta=np.arctan2(np.sin(r-rg),np.cos(tg)*np.tan(t)-np.sin(tg)*np.cos(r-rg))-np.radians(g.pa.to_numpy())
    q=g.q.to_numpy()
    R=g['size'].to_numpy()
    d=np.hypot(sep*np.cos(theta)/(R/np.sqrt(q)),sep*np.sin(theta)/(R*np.sqrt(q)))
    err=float(np.max(abs(sep-g.centre_sep.to_numpy())))
    assert err<1.e-5
    choices=[[] for _ in range(len(a))]
    for i in np.where((d<=2)&(sep<=20))[0]:
        choices[g.idx.iat[i]].append((d[i],i,bool(g.conflict_merge.iat[i])))
    for x,opts in zip(a.itertuples(),choices):
        opts.sort()
        assert x.plausible==len(opts)
        if not opts:
            assert x.status in ['unknown_coverage','apparent_hostless','unresolved_size']
            continue
        first,index,_=opts[0]
        conflict=any(k[-1] for k in opts) or len(opts)>1 and opts[1][0]-first<=max(.25,.5*first)
        if conflict:assert x.ambiguous and pd.isna(x.host_id)
        else:assert x.associated and x.host_id==g.sid.iat[index] and abs(x.normalized_offset-first)<1.e-5
    return err
def dm(z):
    integral=quad(lambda x:(.3*(1+x)**3+.7)**(-.5),0,z,epsabs=1.e-13)[0]
    return 25+5*math.log10(299792.458*(1+z)*integral/70)
def distances(a):
    test=[]
    for sel,mu,sigma,pre in [(a.dist_available,'z_host','z_sigma',''),(a.photo_usable,'photo_z','photo_error','photo_')]:
        assert a[pre+'M_50'].notna().equals(sel)
        f=a.loc[sel]
        means=f[mu].to_numpy()[:,None]; widths=f[sigma].to_numpy()[:,None]
        z=truncnorm.ppf([.025,.16,.5,.84,.975],-means/widths,np.inf,loc=means,scale=widths)
        dm_alt=np.vectorize(dm)(z)
        mags=f.apparent_peak.to_numpy()[:,None]-dm_alt[:,::-1]
        tab=f[[pre+'M_'+v for v in ['025','16','50','84','975']]].to_numpy()
        assert (np.diff(tab,axis=1)>0).all()
        test.append(float(np.max(abs(mags-tab))))
    assert max(test)<1.e-8
    return max(test)
def main():
    c=check('verify.py')
    tracked(D/'VERIFY_PLAN.md')
    for v in ['eligibility','prefix','cones','prelabel','audit']:verify(D/v)
    assert subprocess.run(['git','-C',str(D),'merge-base','--is-ancestor','4d82ed5','7ede5fe']).returncode==0
    a=pd.read_parquet(D/'prelabel/associations.parquet')
    allowed(a)
    assert len(a)==3688 and a.idx.is_unique and not set(['kind','label','family','score','catalog','protected'])&set(a)
    assert a.calendar_capped.eq(a.deadline_utc.ge(pd.Timestamp('2024-01-01'))).all()
    assert not (a.twomrs_host&~a.TwoMRS_prior).any()
    for name,sc in c['sources'].items():
        assert (a[name+'_prior']==(a.trigger_utc.dt.normalize()>pd.Timestamp(sc['release']))).all()
        assert (a.trigger_utc-pd.Timedelta(days=365)>pd.Timestamp(sc['last_image'])+pd.Timedelta(days=1)).all()
    assert not a.contamination.any()
    assert (a[['associated','ambiguous','unknown_coverage','apparent_hostless','unresolved_size']].sum(axis=1)==1).all()
    assert a.dist_available.eq(a.spec_usable|a.photo_usable).all()
    assert a.loc[~a.associated,['g_minus_r','normalized_offset','z_host','M_50','host_id']].isna().all().all()
    g=pd.read_parquet(D/'cones/galaxies.parquet')
    maxsep=sky_test(a,g)
    magnitude=distances(a)
    z=a.merge(pd.read_csv(D/'audit/class_ledger.csv'),on=['idx','parent','survey','stage','year'],validate='1:1')
    assert len(z)==len(a)
    tab=pd.read_csv(D/'audit/coverage.csv',float_precision='round_trip')
    f=tab[tab.subset=='all'].iloc[:,1:].reset_index(drop=True)
    s=tab[tab.subset=='exclude_imaging_flags'].iloc[:,1:].reset_index(drop=True)
    pd.testing.assert_frame_equal(f,s)
    checked=0
    for row in f.itertuples():
        if row.dimension not in ['year','stage','all']:continue
        part=z
        if row.dimension!='all':part=z[z[row.dimension].astype(str)==row.value]
        if row.family!='all':part=part[part.family==row.family]
        assert row.n==len(part)
        if row.n==0:continue
        for k in ['associated','ambiguous','apparent_hostless','unknown_coverage','spec_usable','photo_usable','dist_available','contamination']:
            v=int(part[k].sum())
            assert v==getattr(row,k)
            ci=binomtest(v,row.n).proportion_ci(method='wilson')
            np.testing.assert_allclose([ci.low,ci.high],[getattr(row,k+'_lo'),getattr(row,k+'_hi')],rtol=0,atol=1.e-12)
            checked+=1
    dest=D/'verification'
    dest.mkdir()
    seal(dest,max_separation_delta_arcsec=maxsep,positions=len(a),rate_intervals_verified=checked,
        photo_magnitude_intervals=int(a.photo_usable.sum()),preferred_magnitude_intervals=int(a.dist_available.sum()),
        max_magnitude_delta=magnitude,exclusion_tables_identical=True,
        python=platform.python_version(),versions={x:version(x) for x in ['numpy','pandas','pyarrow','scipy']})
    print('Verified',len(a),'assignments and',checked,'coverage intervals. Maximum independent magnitude delta',magnitude)
if __name__=='__main__':main()
