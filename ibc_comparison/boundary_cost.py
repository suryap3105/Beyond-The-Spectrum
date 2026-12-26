"""Estimate a separate review utility for an explicit IIb false alarm cost."""
from candidate import CACHE,allocate,pd,np
from specialists import boundary
from sklearn.metrics import roc_auc_score,average_precision_score
from pivot_results import hit


def utility(ibc,risk,cost):
    if cost<0:
        raise ValueError('Specify a nonnegative cost')
    return ibc*(1-cost*risk/(1-risk).clip(lower=.001))


def run():
    rows=[]
    for survey in ['ZTF','ATLAS']:
        for view in ['base','thin']:
            d=pd.read_csv(CACHE/(('queue_' if view=='base' else 'thin_')+survey+'.csv'),index_col='parent')
            ix=(d.y==1)|d.label.eq('SN IIb')
            for mode,a in [('routed','final'),('blind','blind')]:
                m=sum(pd.read_parquet(CACHE/f'special_{day}_{view}.parquet').loc[d.index,mode+'_boundary']
                      for day in [30,60,90])/3
                raw=roc_auc_score(d.y[ix],-m[ix])
                for cost in [0,1,2,3,4]:
                    v=utility(d[a],m,cost)
                    p=d.assign(score=v)
                    r=p.sort_values('score',ascending=False)
                    h=r.iloc[:np.where(r.y.cumsum()>=.6*p.y.sum())[0][0]+1]
                    for slots in [0,3]:
                        keep=allocate(v,d.n_seen,d.year,sparse_slots=slots)
                        rows.append(dict(survey=survey,view=view,mode=mode,cost=cost,reserved=slots,
                            AP=average_precision_score(d.y,v),AUC_IIb=roc_auc_score(d.y[ix],v[ix]),
                            expert_AUC=raw,**hit(d,keep),IIb60=h.label.eq('SN IIb').sum(),FP60=len(h)-h.y.sum()))
    out=pd.DataFrame(rows)
    out.to_csv(CACHE/'boundary_cost.csv',index=False)
    print(out[out.view=='base'][['survey','mode','cost','reserved','AP','AUC_IIb','hit','IIb','sparse_hit','IIb60','FP60']].round(4).to_string(index=False))


if __name__=='__main__':
    run()
