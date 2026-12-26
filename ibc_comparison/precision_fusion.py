"""Cost decisions with separate dense and sparse evidence. All model comparisons are exploratory."""
from precision_metrics import *
from precision_trade import read,prob
from threadpoolctl import threadpool_limits

def combine(p,prior,risk,n):
    # The full models include per-template fits, the compact models aggregate by family.
    groups={'current':['original','screen'],'refit':['original','late'],
            'temporal':['original','screen','late'],
            'templates':['original','screen','full'],
            'pair':['original','screen','full_pair'],
            'compact':['original','screen','small_pair'],
            'mixture':['original','screen','full_pair','small_pair'],
            'physical':['original','screen','late','full'],
            'mixed_pair':['original','screen','late','full_pair','small_pair'],
            'spectrum':['original','screen','full','small','joint'],
            'combined':['original','screen','late','full','small','joint']}
    old=cost_ratio(p['original'],prior)
    low=np.asarray(n)<14
    votes=np.column_stack([cost_ratio(p[k],prior) for k in ['screen','full','small','joint','late']])
    support=np.median(votes,axis=1)
    for key,names in groups.items():
        base=np.mean([p[k] for k in names],axis=0)
        for method,scale in [('plain',0.),('mild',.5),('full',1.)]:
            a=base.copy()
            move=scale*risk*a[:,2]
            a[:,2]-=move
            a[:,1]+=move
            s=cost_ratio(a,prior)
            for mode,fallback in [('old',old),('majority',np.maximum(old,support)),
                                  ('strong',np.maximum(old,support/2))]:
                yield key+'_'+method+'_'+mode,np.where(low,fallback,s)

def load_data():
    d=baseline()
    tr=cohort().query("status=='train'")
    order=['Ia','II','Ibc']
    prior=tr.family.value_counts(normalize=True).reindex(order).values
    m=pd.read_parquet(DEST/'rankers.parquet').loc[d.index]
    p={'original':prob(d,'final'),'screen':read('screen',d)[order].values,'late':read('late',d)[order].values}
    for tag in ['full','small','joint']:
        p[tag]=prob(m,'fixed_'+tag+'_more_blend')
        p[tag+'_pair']=prob(m,'fixed_'+tag+'_more_pair')
    risk=d[['routed_boundary_'+str(day) for day in [30,60,90]]].mean(axis=1).values
    return d,p,prior,risk

def summarize():
    d,p,prior,risk=load_data()
    scores=pd.DataFrame(dict(combine(p,prior,risk,d.n)),index=d.index)
    expected=read('decisions_by_parent',d)
    np.testing.assert_allclose(scores.current_mild_old,expected.pool_mild_sparse_old)
    scores.to_parquet(DEST/'fusion.parquet')
    out=[]
    for tag,v in scores.items():
        k=v>1
        row=dict(arm=tag,AP=average_precision_score(d.y,v),**decision(d,k))
        row['lost_old_cost']=int((~k&d.old_cost)@d.y)
        row['new_old_cost']=int((k&~d.old_cost)@d.y)
        for year in sorted(d.year.unique()):
            m=d.year==year
            row[f'TP{year}']=int((k&m)@d.y)
            row[f'FP{year}']=int((k&m).sum()-row[f'TP{year}'])
        for n in [20,36]:
            row[f'tp_cap{n}']=int((v>np.sort(v[d.y==0])[::-1][n])@d.y)
        row['fp_any65']=int((v[d.y==0]>=np.sort(v[d.y==1])[::-1][64]).sum())
        out.append(row)
    a=pd.DataFrame(out)
    a['pareto']=[not ((a.tp>=r.tp)&(a.fp<=r.fp)&((a.tp>r.tp)|(a.fp<r.fp))).any() for r in a.itertuples()]
    a.to_csv(DEST/'fusion.csv',index=False)
    cols=['arm','tp','fp','retained','lost_old_cost','sparse','Ia','IIb','II_other','F1','tp_cap20','tp_cap36','fp_any65']
    print(a[a.pareto|a.arm.eq('current_mild_old')].sort_values('fp')[cols].round(4).to_string(index=False))
    print('Unchanged original cost positives',flush=True)
    print(a.query('lost_old_cost==0 and tp>=67').sort_values('fp')[cols].head(8).round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        summarize()
