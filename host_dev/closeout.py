from host import *
from a_results import B,SEED,K
def main():
    a,h=setup('closeout.py','CLOSEOUT.md','a_results.py')
    for f in ['ab_checks','host_results','host_scores','numerical']:checked(f)
    confirmed('a_cv')
    key=['arm','k','seed']
    t=pd.read_csv(D/'host_results/seeds.csv').set_index(key,verify_integrity=True).sort_index().reset_index()
    ci=pd.read_csv(D/'numerical/seed_intervals.csv').set_index(key,verify_integrity=True).sort_index().reset_index()
    assert (t[['arm','k','seed','tp']].values==ci[['arm','k','seed','tp']].values).all()
    np.testing.assert_allclose(t.enrichment,ci.enrichment)
    v=a.iloc[924:].reset_index(drop=True)
    s=pd.read_parquet(D/'host_scores/predictions.parquet').reset_index(drop=True)
    admit=pd.read_csv(D/'a_cv/frozen.csv').admit.to_numpy()
    y=families(a).to_numpy()[924:]
    rng=np.random.default_rng(SEED)
    draws=[]
    for yr in (2021,2022,2023):
        idx=np.flatnonzero(v.year==yr)
        draws.append(np.vstack([idx,rng.choice(idx,(B,len(idx)),replace=True)]))
    raw=pd.read_csv(D/'host_results/overlap.csv')
    intervals=[]
    for name in ['H1','H2']:
        keep={}
        for seed in range(82037,82042):
            m=np.where(admit,s[name+'_'+str(seed)].fillna(-1e6),-1e6)
            for k in K:keep[seed,k]=[]
            for ids in draws:
                val=m[ids]
                sorted_val=np.sort(val,axis=1)
                for k in K:
                    flags=val>sorted_val[:,[-k-1]]
                    keep[seed,k].append(flags)
        for r in raw[raw.arm==name].itertuples():
            I=U=0
            for left,right in zip(keep[r.seed1,r.k],keep[r.seed2,r.k]):
                I=I+(left&right).sum(1);U=U+(left|right).sum(1)
            assert I[0]==r.intersection and U[0]==r.union
            intervals.append([name,r.k,r.seed1,r.seed2,I[0],U[0],I[0]/U[0],*np.quantile(I[1:]/U[1:],[.025,.975])])
    dest=D/'closeout';dest.mkdir()
    write(dest/'overlap_with_ci.csv',pd.DataFrame(intervals,columns='arm k seed1 seed2 intersection union jaccard low high'.split()))
    rows=[]
    for role,mask in [('all',np.ones(len(y),bool)),('Ibc',y==1),('controls',y!=1)]:
        n=int(sum(mask));x=int(sum(admit&mask))
        rows.append([role,n,x,*wil(x,n)])
    write(dest/'admission.csv',pd.DataFrame(rows,columns='label n admitted rate low high'.split()))
    complete(dest,pairs=len(intervals),seeds=len(t))
    print(rows)
if __name__=='__main__':main()
