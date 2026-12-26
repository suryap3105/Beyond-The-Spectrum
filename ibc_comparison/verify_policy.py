"""Verify the boundary head for both surveys, sparse policy and all cost tables."""
from candidate import *
from boundary_cost import utility
from pivot_results import hit
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest

def main():
    p,curves=meta()
    alternate=[]
    results=pd.read_csv(CACHE/'boundary_cost.csv')
    for survey in ['ZTF','ATLAS']:
        model=Candidate(survey)
        for view in ['base','thin']:
            d=pd.read_csv(CACHE/(('queue_' if view=='base' else 'thin_')+survey+'.csv'),index_col='parent',float_precision='round_trip')
            for mode,arm in [('blind','blind'),('routed','final')]:
                q=sum(pd.read_parquet(CACHE/f'special_{day}_{view}.parquet').loc[d.index,mode+'_boundary'] for day in (30,60,90))/3.
                if view=='base':
                    ix=d.index[:12].union(d[d.label.eq('SN IIb')].index[:5])
                    sample=model.review({k:curves[k] for k in ix},p.loc[ix,['ext0','ext1','z']],d.loc[ix,'year'],
                                        no_z=mode=='blind',sparse_slots=3,iib_cost=2.)
                    np.testing.assert_allclose(sample.Ibc,d.loc[ix,arm],rtol=0,atol=1.e-10)
                    np.testing.assert_allclose(sample.iib_risk,q.loc[ix],rtol=0,atol=1.e-10)
                for r in results.query('survey==@survey and mode==@mode and view==@view').itertuples():
                    s=utility(d[arm],q,r.cost)
                    keep=allocate(s,d.n_seen,d.year,sparse_slots=r.reserved)
                    vals=hit(d,keep)
                    assert all(v==getattr(r,k) for k,v in vals.items())
                    np.testing.assert_allclose(average_precision_score(d.y,s),r.AP)
                    if r.cost==2 and r.reserved==3:
                        old=allocate(d[arm],d.n_seen,d.year,sparse_slots=3)
                        diff=keep!=old
                        b=(d.y==1)&diff
                        print(survey,view,mode,vals,'fixed p',binomtest(int((b&keep).sum()),int(b.sum())).pvalue if b.any() else 1.)
                        for year,g in d.groupby('year'):
                            alternate.append(dict(survey=survey,view=view,mode=mode,year=year,**hit(g,keep.loc[g.index])))
                        if survey=='ZTF' and view=='base' and mode=='blind':
                            d.assign(utility=s,selected=keep,iib_risk=q).to_csv(CACHE/'review_ZTF_blind.csv')
    pd.DataFrame(alternate).to_csv(CACHE/'alternative.csv',index=False)


if __name__=='__main__':
    main()
