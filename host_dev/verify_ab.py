from host import *
from scipy.stats import rankdata
def main():
    a,h=setup('verify_ab.py','VERIFY_AB.md')
    for name in ['a_input','a_svi','a_spp','a_cv','a_results','b_prelabel','b_results']:confirmed(name)
    for name in ['leak','host_scores','host_results']:checked(name)
    for f,k in [('E_CONFIG.json','P0prime_config'),('E/fit/P0prime.joblib','P0prime'),('E/outer_scores/locked.parquet','gate_and_combined_archive')]:
        pinned(T/f,h[k])
    assert subprocess.check_output(['git','-C',str(T),'rev-parse','HEAD']).decode().strip()==h['gate_e']
    cv=pd.read_csv(D/'a_spp/cv.csv')
    y=families(a)
    sup=pd.read_csv(D/'a_cv/support.csv').supported
    roster=pd.read_csv(D/'a_input/roster.csv')
    assert sum(roster.actual_train)==893 and sum(y[roster.actual_train]==1)==116
    for name,n in [('early',924),('pool',3688)]:
        grp=cv[cv.cohort.eq(name)]
        assert sorted(grp.idx)==list(range(n)) and grp.fold.nunique()==10
        for f,g in grp.groupby('fold'):
            tr=set(range(n)) - set(g.idx)
            supported=[i for i in tr if sup[i]]
            assert (len(supported)==g.training).all() and g.SP.between(0,1).all()
            assert g.ibc_train.eq(sum(y[supported]==1)).all()
    z=pd.read_parquet(D/'leak/host_features.parquet')
    assert z.parent.equals(a.parent)
    s=z.dated_z.notna()
    assert z.spec_mjd[s].lt(np.floor(a.start[s])).all()
    assert z.method.isin(['missing','SDSS_dated','PS1_STRM']).all()
    pairs=pd.read_csv(D/'leak/pairs.csv',dtype={'host_objID':str,'control_objID':str})
    assert len(set(pairs.host_objID)|set(pairs.control_objID))==2*len(pairs)
    assert ((pairs.host_rKronMag-pairs.control_rKronMag).abs()<=.5+1e-12).all()
    assert ((pairs.host_dated_z-pairs.control_dated_z).abs()<=.01*(1+pairs.host_dated_z)+1e-12).all()
    b=pd.read_parquet(D/'b_prelabel/audit.parquet')
    assert not b.ps1_overlap.any() and b.field_supported.mean()>=.95 and b.timely.equals(a.year.ge(2021))
    pred=pd.read_csv(D/'b_results/missingness_predictions.csv',float_precision='round_trip')
    t=pred.idx.map(y).eq(1)
    assert t.sum()==107 and len(pred)==2764
    r=rankdata(pred.p)
    auc=(r[t].sum()-107*108/2)/(107*(2764-107))
    assert abs(auc-read(D/'b_results/receipt.json')['auc'][0])<1e-13
    H=D/'host_results'
    sc=pd.read_csv(H/'scores.csv',float_precision='round_trip').set_index('idx')
    assert np.array_equal(sc.index,a.idx[924:]) and (y[924:]==1).sum()==107
    q=pd.read_csv(H/'members.csv')
    stats=pd.read_csv(H/'summary.csv')
    old=pd.read_csv(D/'a_cv/frozen.csv')
    aq=pd.read_csv(D/'a_results/selected.csv')
    baseline=stats[stats.scope=='all'].set_index(['arm','k','metric']).value
    tests=0
    for k in [10,25,50]:
        for arm in sc.columns:
            chosen=set()
            for yr in [2021,2022,2023]:
                ids=sc.index[a.year[924:].eq(yr)]
                if arm=='H3':
                    ok=sc.loc[ids,['P0','SP']].dropna()
                    x=ok.rank(method='average',pct=True).mean(axis=1)
                    np.testing.assert_allclose(sc.loc[x.index,arm],x,atol=1e-14,rtol=0)
                val=sc.loc[ids,arm].dropna()
                chosen.update(val.index[val.rank(method='max',ascending=False)<=k])
            assert chosen==set(q[(q.arm==arm)&(q.k==k)].idx)
            if arm=='P0':assert chosen==set(np.flatnonzero(old['P0prime_K'+str(k)])+924)
            if arm in ('P0','SP'):assert chosen==set(aq[(aq.arm==arm)&(aq.k==k)&(aq.population=='frozen_gate')].idx)
            tp=int(sum(y[list(chosen)]==1))
            for key,v in [('reviews',len(chosen)),('tp',tp),('fp',len(chosen)-tp),('precision',tp/len(chosen)),('recall',tp/107),('enrichment',tp*2764/(107*len(chosen)))]:
                assert abs(baseline[arm,k,key]-v)<1e-10
                tests+=1
                for ref in ['P0','SP']:
                    if ref!=arm:
                        assert abs(baseline[arm+'-'+ref,k,key]-v+baseline[ref,k,key])<1e-10
                        tests+=1
    for d in stats[stats.method=='Wilson'].itertuples():
        subset=stats[(stats.scope==d.scope)&(stats.arm==d.arm)&(stats.k==d.k)].set_index('metric').value
        count=subset['reviews'] if d.metric=='precision' else d.ibc
        if not count:continue
        p=subset['tp']/count
        for bound in [d.low,d.high]:
            assert abs(count*(p-bound)**2-1.95996398454**2*bound*(1-bound))<1e-8
            tests+=1
    out=D/'ab_checks';out.mkdir()
    complete(out,screen_auc=auc,matched=len(pairs),dated_spectra=int(s.sum()),rank_lists=15,diagnostic_folds=20,checks=tests,gate_e_intact=True)
    print(tests,'point and interval checks')
if __name__=='__main__':main()
