"""Exploratory checks on the saved out-of-time scores. Fixed labels throughout."""
import numpy as np
import pandas as pd
from cohorts import RESULT
from evaluate import DRAWS,counts,score

def bounds(x):
    return np.quantile(x,[.025,.975])

def cluster(g,diff):
    month=(pd.Timestamp('1858-11-17')+pd.to_timedelta(g.start,unit='D')).dt.month
    c=pd.DataFrame(dict(year=g.year,month=month,delta=diff))
    stats=c.groupby(['year','month']).delta.agg(['sum','size']).reset_index()
    w=counts(np.random.default_rng(901),stats.year.to_numpy(),DRAWS)
    return dict(months=len(stats),value=diff.mean(),
                **dict(zip(['lo','hi'],bounds((w@stats['sum'])/(w@stats['size'])))))

def shifts(g,base='Villar'):
    y=g.y.to_numpy()
    return (g[base].to_numpy()-y)**2-(g.OANet.to_numpy()-y)**2

def parent_ci(g,base='Villar'):
    rng=np.random.default_rng(901)
    d=shifts(g,base)
    vals=np.concatenate([counts(rng,g.year.to_numpy(),100)@d/len(d) for _ in range(DRAWS//100)])
    return dict(n=len(g),P=g.y.sum(),value=d.mean(),**dict(zip(['lo','hi'],bounds(vals))))

def main():
    scores=pd.read_csv(RESULT/'predictions.csv')
    audit=pd.read_csv(RESULT/'evidence.csv')
    conflicts=set(audit[audit.cross_boundary].parent)
    linked=set(audit[audit.index_match].parent)
    check=[]; flips=[]; clusters=[]; clean=[]
    for panel,g in scores.groupby('panel'):
        if panel=='Transfer':
            continue
        diff=shifts(g)
        clusters.append(dict(panel=panel,**cluster(g,diff)))
        for ref in ['Boost','Joint','Shape','Bright','AugJoint','AugShape']:
            check.append(dict(panel=panel,base=ref,**parent_ci(g,ref)))
        for name,d in [('conflicts_removed',g[~g.parent.isin(conflicts)]),('inventory_match',g[g.parent.isin(linked)])]:
            if len(d):
                clean.append(dict(panel=panel,group=name,**parent_ci(d),
                               OANet_hits=score(d,'OANet')['hits'],Villar_hits=score(d,'Villar')['hits']))
        # Recompute binary loss under the opposite label. The model is held fixed.
        alt=(g.Villar-(1-g.y))**2-(g.OANet-(1-g.y))**2
        harm=(diff-alt).sort_values(ascending=False)
        stop=np.flatnonzero(harm.cumsum().to_numpy()>=diff.sum())
        flips.append(dict(panel=panel,minimum_flips=int(stop[0]+1) if len(stop) else np.nan,
                         worst_one=(diff.sum()-harm.iloc[0])/len(g),first=g.loc[harm.index[0],'parent']))
    for k,rows in [('month_clusters',clusters),('alternatives',check),('flip_stress',flips),('label_sensitivity',clean)]:
        pd.DataFrame(rows).to_csv(RESULT/f'{k}.csv',index=False)
        print(k,pd.DataFrame(rows).round(5).to_string(index=False))

if __name__=='__main__':
    main()
