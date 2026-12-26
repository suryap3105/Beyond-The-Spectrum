"""Rank inputs only. Never deserialize an array outside the cleared key set."""
from confirmation.clear import *
import joblib.numpy_pickle as j
def extract(keys):
    kept=set(keys)
    path=R/'visits.joblib'
    old=j.NumpyArrayWrapper.read_array
    def restricted(wrapper,unpickler,ensure_native_byte_order):
        key=unpickler.stack[-1]
        assert isinstance(key,str) and not wrapper.dtype.hasobject
        if key in kept:return old(wrapper,unpickler,ensure_native_byte_order)
        f=unpickler.file_handle
        if wrapper.safe_get_numpy_array_alignment_bytes() is not None:
            f.seek(int.from_bytes(f.read(1),'little'),1)
        f.seek(int(np.prod(wrapper.shape))*wrapper.dtype.itemsize,1)
        return None
    j.NumpyArrayWrapper.read_array=restricted
    try:
        with path.open('rb',buffering=0) as f:
            vv=j.NumpyUnpickler(str(path),f,True).load()
    finally:j.NumpyArrayWrapper.read_array=old
    assert set(k for k,v in vv.items() if v is not None)==kept
    return {k:vv[k] for k in keys}
def prep(arr,m,i):
    arr=arr[arr[:,0]-arr[0,0]<=90,:4]
    tm,b,f,e=arr.T
    assert abs(tm.min()-m.start)<1e-4 and np.isin(b,[0,1]).all() and np.isfinite(arr).all()
    scale=10.**(.4*(23.90006562228-m.zp+np.where(b==0,m.ext0,m.ext1)))
    f=f*scale;e=e*scale
    ref=(b==1) if (b==1).any() else (b==0)
    peak=np.argmax(np.where(ref,f,-np.inf))
    x=np.c_[np.full(len(tm),i),tm-tm[peak],b,f/f[peak],e/f[peak]]
    counts=[];var=[]
    for band in [0,1]:
        k=b==band
        counts.append(sum(k&(f>=3*e)))
        var.append(bool(k.any() and np.ptp(f[k])>=3*e[k].mean() and f[k].std()>=e[k].mean()))
    return x,[i,*counts,min(counts)>=5,all(var)],23.90006562228-2.5*np.log10(max(f)),tm.max()
def main():
    register()
    verify(C/'identity');verify(C/'forecast')
    m=pd.read_csv(C/'identity/eligible.csv',float_precision='round_trip')
    dev=pd.read_csv(D/'a_input/roster.csv').iloc[924:]
    keys=m.parent.tolist()+dev.parent.tolist()
    assert len(set(keys))==len(keys)
    vv=extract(keys)
    meta=pd.read_parquet(R/'parents.parquet',columns=['parent','start','zp','ext0','ext1'],filters=[('parent','in',keys)])
    if 'parent' in meta:meta=meta.set_index('parent')
    meta=meta.loc[keys]
    hist=pd.read_parquet(D/'a_input/lightcurves.parquet')
    good=short=0
    for r in dev.itertuples():
        x,*_=prep(vv[r.parent],meta.loc[r.parent],r.idx)
        y=hist.loc[hist.idx.eq(r.idx)].to_numpy()
        if len(y)!=len(x):
            assert r.calendar_capped and len(y)<len(x)
            short+=1
        else:
            np.testing.assert_allclose(y,x,rtol=1.e-6,atol=1.e-6)
            good+=1
    print('identical prefixes, truncated',good,short)
    assert (good,short)==(2681,83)
    ids=m.parent.tolist()
    fl=[('parent','in',ids)]
    cols=['parent','horizon','combined_blind_raw','combined_blind_admit','physical_blind_admit','temporal_admit','n','span']
    z=pd.read_parquet(R/'locked.parquet',columns=cols,filters=fl+[('horizon','==',90)]).xs(90,level='horizon').loc[ids]
    assert len(z)==len(m) and z.combined_blind_admit.eq(z.physical_blind_admit|z.temporal_admit).all()
    feats=pd.read_parquet(R/'features_90.parquet',columns=['parent','peak','n'],filters=fl)
    if 'parent' in feats:feats=feats.set_index('parent')
    m['idx']=np.arange(len(m))
    m['start']=m.parent.map(meta.start)
    m['trigger_utc']=todate(m.start)
    m['decision_utc']=m.trigger_utc+pd.Timedelta(days=90)
    assert m.trigger_utc.dt.year.equals(m.year.astype(m.trigger_utc.dt.year.dtype)) and m.trigger_utc.lt('2026-07-01').all()
    m['admit']=z.combined_blind_admit.to_numpy()
    m['combined']=z.combined_blind_raw.to_numpy()
    m['n']=z.n.to_numpy()
    m['sparse']=m.n.lt(14)
    m['apparent_peak']=m.parent.map(feats.peak)
    m['TwoMRS_prior']=m.trigger_utc.gt('2017-09-19')
    arr=[];aud=[]
    for r in m.itertuples():
        x,checks,peak,last=prep(vv[r.parent],meta.loc[r.parent],r.idx)
        assert len(x)==r.n==feats.loc[r.parent,'n'] and abs(peak-r.apparent_peak)<1e-5
        assert abs(np.ptp(x[:,1])-z.span.iloc[r.idx])<1.e-5
        arr.append(x);aud.append(checks+[last])
    out=C/'prefix';out.mkdir()
    v=pd.DataFrame(np.vstack(arr),columns=['idx','t','band','flux','sigma']).astype({'idx':'int32','band':'int32'})
    v.to_parquet(out/'lightcurves.parquet',index=False)
    write(out/'quality.csv',pd.DataFrame(aud,columns=['idx','blue','red','count_pass','variability_pass','last_mjd']))
    m.to_parquet(out/'eligible.parquet',index=False)
    write(out/'coordinates.csv',m[['idx','ra','dec']])
    seal(out,parents=len(m),observations=len(v),identical_development=good,shortened=short,identical_confirmation=len(m))
    print(m.groupby(['year','source']).agg({'admit':['sum','size'],'n':'max','sparse':'sum'}))
if __name__=='__main__':main()
