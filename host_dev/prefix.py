from base import *
def run():
    c=check('prefix.py')
    verify(D/'eligibility')
    a=pd.read_parquet(D/'eligibility/events.parquet')
    allowed(a)
    roles=read(T/'E/plan/inputs.json')
    source=read(pinned(R/'sources.json',roles['sources.json']))
    fn='ibc_comparison/extended/objects.csv'
    ex=pd.read_csv(pinned(BASE/fn,source[fn]),usecols=['parent','zp','ext0','ext1'],float_precision='round_trip').set_index('parent')
    cutoff=(pd.Timestamp('2024-01-01')-pd.Timestamp('1858-11-17')).days
    late=a.deadline_utc.ge(pd.Timestamp('2024-01-01'))
    core=a.source.eq('core')
    assert not (late&~core).any()
    cols=['parent','oid','mjd','flux','sigma','band']
    fn='oanet_0.8/data/processed/development.parquet'
    v=pd.read_parquet(pinned(BASE/fn,roles[fn]),columns=cols,filters=[('parent','in',a.loc[core,'parent'].tolist()),('mjd','<',cutoff)])
    assert v.mjd.lt(cutoff).all()
    parents=a.set_index('parent')
    assert v.oid.eq(v.parent.map(parents.oid)).all()
    v=v[v.flux.ge(5*v.sigma)&v.mjd.ge(v.parent.map(parents.start)-1.e-8)&v.mjd.le(v.parent.map(parents.start)+90)].copy()
    v['ext']=np.where(v.band==0,v.parent.map(ex.ext0),v.parent.map(ex.ext1))
    v['mag']=23.9000656-2.5*np.log10(v.flux*10**(.4*(23.90006562228-v.parent.map(ex.zp)+v.ext)))
    rec=v.groupby('parent').agg(start=('mjd','min'),n=('mjd','size'),peak=('mag','min'))
    assert set(rec.index)==set(a.loc[core,'parent'])
    np.testing.assert_allclose(rec.start,parents.loc[rec.index,'start'],rtol=0,atol=1.e-6)
    normal=a[core&~late].set_index('parent')
    np.testing.assert_allclose(normal.apparent_peak,rec.loc[normal.index,'peak'],rtol=0,atol=1e-6)
    assert (normal.visits==rec.loc[normal.index,'n']).all()
    a.loc[late,'apparent_peak']=a.loc[late,'parent'].map(rec.peak)
    a.loc[late,'visits']=a.loc[late,'parent'].map(rec.n)
    a['calendar_capped']=late
    a['sparse']=a.visits.lt(14)
    out=D/'prefix'
    out.mkdir()
    a.to_parquet(out/'events.parquet',index=False)
    seal(out,n=len(a),capped_windows=int(late.sum()),unchanged_windows_verified=len(normal))
    print('Matched archived prefix for',len(normal),'core parents. Calendar bound applied to',int(late.sum()),'windows.')
if __name__=='__main__':run()
