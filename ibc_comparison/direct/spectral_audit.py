"""Paired object bootstrap, actual matched coverage and direct spectral diagnostic API."""
from hydrogen import np,pd,HERE,read_flux,measure,refs,threadpool_limits
from sklearn.metrics import roc_auc_score

def observed_spectrum(wavelength,flux,z,library,rest=False):
    """Supply optical wavelength in Angstrom and flux per unit wavelength. Missing spectra abstain."""
    if not rest and (not np.isfinite(z) or not -.01<z<.5):return None
    a=read_flux(wavelength,flux,z,rest=rest)
    if a is None:return None
    frame,curves=library
    return measure(curves,frame,np.asarray([a[0]])).iloc[0].to_dict()

def compare(t):
    a=t[t.species.isin(['IIb','Ibc'])]
    y=a.species.eq('IIb').to_numpy()
    rng=np.random.default_rng(1548)
    i=rng.choice(np.flatnonzero(y),(10000,y.sum()))
    j=rng.choice(np.flatnonzero(~y),(10000,(~y).sum()))
    def auc(v):
        d=v[i][:,:,None]-v[j][:,None,:]
        return ((d>0)+.5*(d==0)).mean(axis=(1,2))
    out=[]
    for k1,k2 in [('balmer_IIb_margin','outside_IIb_margin'),('full_IIb_margin','outside_IIb_margin'),
                  ('balmer_IIb_margin','full_IIb_margin'),('balmer_IIb_margin','joint_depth')]:
        v,w=a[k1].to_numpy(),a[k2].to_numpy()
        l,h=np.quantile(auc(v)-auc(w),[.025,.975])
        out.append(dict(first=k1,second=k2,difference=roc_auc_score(y,v)-roc_auc_score(y,w),lo=l,hi=h))
    pd.DataFrame(out).to_csv(HERE/'paired_spectra.csv',index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))

def run():
    t=pd.read_csv(HERE/'per_spectrum.csv')
    d=t[t['sample']=='OSC']
    assert d.name.is_unique
    compare(d)
    events=pd.read_csv(HERE/'events.csv',index_col='parent',low_memory=False)
    z=t[t['sample']=='ZTF'].sort_values('time').drop_duplicates('name').set_index('name')
    cases=events[events.arm.eq('assisted')].copy()
    assert cases.index.is_unique
    matched=cases.join(z[['time','joint_depth','balmer_IIb_margin','full_Ia_margin','full_vote','consistent_Ia','consistent_IIb','consistent_II']])
    matched['usable']=matched.time.notna()
    matched['spectral_warning']=matched.consistent_Ia.eq(True)|matched.consistent_IIb.eq(True)
    matched.loc[matched.usable].to_csv(HERE/'matched.csv')
    records=[]
    for tag,group in matched.groupby('period'):
        for key in ['automatic','protected','wide']:
            a=group[group[key]]
            y=a.family.eq('Ibc')
            records.append(dict(period=tag,decision=key,objects=len(a),tp=y.sum(),fp=(~y).sum(),
                                matched_tp=(a.usable&y).sum(),matched_fp=(a.usable&~y).sum(),
                                lost=(y&a.spectral_warning).sum(),removed=(~y&a.spectral_warning).sum()))
    cov=pd.DataFrame(records)
    cov.to_csv(HERE/'spectral_coverage.csv',index=False)
    print(cov.to_string(index=False))
    # An agreed template warning is advisory. No vote uses classification metadata of the target.
    print(pd.crosstab(d.species,d.consistent_Ia|d.consistent_IIb))
    print('Median span of common trough depth over smoothing and redshift changes',np.median(d.joint_max-d.joint_min))
    for key in ['balmer_IIb_margin','joint_depth']:
        a=d[d.species.isin(['Ibc','IIb'])]
        threshold=a.loc[a.species.eq('Ibc'),key].max()
        print(key,'post hoc Ibc maximum',threshold,'IIb above',sum(a.loc[a.species.eq('IIb'),key]>threshold))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()

