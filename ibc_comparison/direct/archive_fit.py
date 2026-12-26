"""Already opened V10 time blocks, out of time for the Ibc model. Never train here."""
from additional import HERE,ROOT,BASE,angle,cKDTree,sky,pd,np,json,joblib,clip
import auto_fit
from threadpoolctl import threadpool_limits
OUT=HERE/'transfer'
OUT.mkdir(exist_ok=True)
def data():
    # No types, predicted probabilities or peak dates from V10.
    v=BASE/'v10'
    table=pd.read_csv(v/'features/cohort.csv',usecols=['parent','object_id','ra','dec','sample','protected','ambiguous','redshift','MWEBV']).rename(columns={'object_id':'oid'})
    b=table[table['sample'].eq('future')&~table.protected&~table.ambiguous&table.parent.str.fullmatch('202[56][a-z]+',na=False)].copy()
    prior=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',usecols=['ZTFID','IAUID','RA','Dec'])
    prior=prior[prior.ZTFID.isin(pd.concat([pd.read_csv(HERE/'extra.csv').oid,pd.read_csv(ROOT/'automatic/pool.csv').oid]))].copy()
    prior['ra']=prior.RA.map(angle)*15
    prior['dec']=prior.Dec.map(angle)
    prior['parent']=prior.IAUID.str[2:]
    prior['oid']=prior.ZTFID
    other=pd.read_csv(BASE/'oanet_0.9/results/flow.csv',usecols=['parent','ra','dec'])
    used=pd.concat([table[~table['sample'].eq('future')|table.protected|table.ambiguous],prior,other]+
         [pd.read_csv(ROOT/name/'objects.csv',usecols=['parent','oid','ra','dec']) for name in ['early','extended']],ignore_index=True)
    near=cKDTree(sky(used.dropna(subset=['ra','dec']))).query(sky(b))[0]*206264.806
    ok=(near>10)&~b.parent.isin(used.parent)&~b.oid.isin(used.oid)&~b.parent.duplicated(False)&~b.oid.duplicated(False)&(cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]*206264.806>10)
    b['z']=b.redshift.where(b.redshift.between(.0001,.5))
    b['ext0']=3.3*b.MWEBV
    b['ext1']=2.29*b.MWEBV
    b['status']=np.where(ok,'pending','overlap')
    p=b.set_index('parent')[['oid','z','ext0','ext1','status']]
    visits=joblib.load(v/'inputs/visits.joblib')
    c={}
    for k,row in p[p.status.eq('pending')].iterrows():
        a=clip(visits[row.oid][0])
        if a is None:
            p.loc[k,'status']='no detection'
            continue
        yr=pd.Timestamp('1858-11-17')+pd.Timedelta(a[0,0],unit='D')
        if yr.year!=int(k[:4]) or yr>=pd.Timestamp('2026-07-01'):
            p.loc[k,'status']='outside dates'
            continue
        p.loc[k,'status']='eligible'
        c[k]=a
    print(pd.crosstab(p.index.str[:4],p.status),flush=True)
    p.to_csv(OUT/'flow.csv')
    p=p.loc[list(c)].copy()
    p['start']=[a[0,0] for a in c.values()]
    p['n']=[len(a) for a in c.values()]
    assert np.isfinite(p[['ext0','ext1']]).all().all()
    print(p.n.describe(),p.z.notna().sum(),flush=True)
    p.to_parquet(OUT/'info.parquet')
    joblib.dump((c,{}),OUT/'photometry.joblib')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        data()
        auto_fit.OUT=OUT
        auto_fit.run()

