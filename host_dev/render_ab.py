"""Render already registered point estimates. No feature computation or scoring."""
from host import *
def numbers(t,metric,scale=1,d=2):
    r=t.loc[metric]
    if not np.isfinite(r.value+r.low+r.high):return 'undefined'
    def v(x):
        if d==0 and x!=int(x):return f'{x:.2f}'
        return f'{x:.{d}f}'
    return v(r.value*scale)+' ['+v(r.low*scale)+', '+v(r.high*scale)+']'
def emit(fn,lines):
    with (D/fn).open('x',encoding='utf8',newline='\n') as o:o.write('\n'.join(lines).rstrip()+'\n')
def main():
    setup('render_ab.py')
    for d in ['host_results','numerical','ab_checks']:checked(d)
    confirmed('a_results')
    H=D/'host_results'
    t=pd.read_csv(H/'summary.csv')
    def name(a):return a.replace('P0','P0′').replace('SP','SP+').replace('-',' − ')
    lines=['# Retrospective results by review capacity','',
        'Every interval is 95%. Brackets on binomial rates are Wilson intervals. The other brackets give paired parent bootstrap percentiles with 2,000 draws, reranking within each season. Intervals condition on fitted scores. Undefined cells have no usable denominator. Parent counts and capacities describe the fixed frame. All results are development evidence.','',
        'P0′ uses the frozen Gate E decisions. SP+ is the matched public-package adaptation. H1 adds host distance. H2 adds the environment and missingness fields. H3 averages within-season percentiles of P0′ and SP+. Subsets intersect the full-season queue and never get extra slots. The host splits below use PS1.','']
    for scope,block in t.groupby('scope',sort=False):
        lines.extend([f"## {scope.replace('_',' ').title()} · {block.n.iloc[0]:,} parents, {block.ibc.iloc[0]} Ibc",''])
        for flag in [False,True]:
            lines.extend(['### '+('Paired differences, first minus second' if flag else 'Observed queues'),'',
                '| K | Arm | Reviews | Ibc | FP | Enrichment × | Recall, % or points |','|---:|---|---:|---:|---:|---:|---:|'])
            for (k,arm),tbl in block.groupby(['k','arm'],sort=False):
                if ('-' in arm)!=flag:continue
                m=tbl.set_index('metric')
                vals=[numbers(m,j,d=0) for j in ['reviews','tp','fp']]+[numbers(m,'enrichment'),numbers(m,'recall',100,1)]
                lines.append(f'| {k} | {name(arm)} | '+' | '.join(vals)+' |')
            lines.append('')
        lines.extend(['### Contamination by catalogue subtype','','| K | Arm | IIb | Peculiar Ia | Other Ia | Other II |','|---:|---|---:|---:|---:|---:|'])
        for (k,arm),tbl in block.groupby(['k','arm'],sort=False):
            if '-' in arm:continue
            m=tbl.set_index('metric')
            lines.append(f'| {k} | {name(arm)} | '+' | '.join(numbers(m,j,d=0) for j in ['IIb','peculiar_Ia','other_Ia','other_II'])+' |')
        lines.append('')
    emit('QUEUES.md',lines)
    F=D/'a_results'
    rank=pd.read_csv(F/'ranking.csv').rename(columns={'estimate':'value','lo':'low','hi':'high'})
    q=pd.read_csv(F/'queues.csv').rename(columns={'estimate':'value','lo':'low','hi':'high'})
    lines=['# Random versus chronological validation','',
           'These are conditional 95% intervals (2,000 paired parent draws within year). Only the operational chronological queue has the archived gate. All diagnostic rankings are ungated. For rank metrics, physically unsupported parents are tied at the bottom. Cross-validation uses one out-of-fold prediction per parent, and predictions from all folds are pooled. K is per observed UTC trigger year. Early seasons can have unused slots. No 2020 events were included.','',
           'Differences in prevalence, fitted training size, survey, feature exposure and date mix mean that a CV difference cannot isolate causation. For the same-parent comparison the pooled random model can learn from other events in the target period.','']
    names={'frozen_gate':'Chronological with gate','chrono_raw':'Chronological without gate','early':'Random CV on 2017–19','pool':'Pooled random CV','pool_comparison_only':'Pooled CV evaluated only on 2021–23'}
    for scope,b in rank.groupby('population',sort=False):
        lines.extend([f"## {names[scope]} · {b.n.iloc[0]:,} parents, {b.ibc.iloc[0]} Ibc",'','| Arm | ROC AUC | Average precision |','|---|---:|---:|'])
        for arm,t0 in b.groupby('arm',sort=False):
            m=t0.set_index('metric')
            lines.append(f'| {name(arm)} | '+numbers(m,'AUC',1,3)+' | '+numbers(m,'AP',1,3)+' |')
        lines.extend(['','| K | Arm | Ibc | Enrichment × | Recall, % or points |','|---:|---|---:|---:|---:|'])
        for (k,arm),tbl in q[q.population.eq(scope)&q.subset.eq('all')].groupby(['k','arm']):
            m=tbl.set_index('metric')
            lines.append(f'| {k} | {name(arm)} | '+numbers(m,'tp',1,0)+' | '+numbers(m,'enrichment')+' | '+numbers(m,'recall',100,1)+' |')
        lines.append('')
    lines.extend(['## Same-parent difference, pooled out-of-fold minus chronological, 2,764 parents','','| Arm | K | Metric | Difference [95% CI] |','|---|---:|---|---:|'])
    for r in pd.read_csv(F/'cv_vs_chrono.csv').itertuples():
        lines.append(f'| {name(r.arm)} | {r.k or "all"} | {r.metric} | {r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}] |')
    emit('RANDOM_CV.md',lines)
if __name__=='__main__':main()
