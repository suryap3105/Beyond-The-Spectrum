"""Human-readable exploratory appendix from the sealed extension only."""
from base import *
E=D/'host_exploration'
def ci(row,m,mul=1,k=2):
    vals=[getattr(row,m+s)*mul for s in ['','_lo','_hi']]
    if not np.isfinite(vals).all():return '—'
    a,b,c=[f'{z:.{k}f}' for z in vals]
    return f'{a} [{b}, {c}]'
def rate(r,m):
    v=getattr(r,m)
    if not r.n:return '—'
    return f'{v} · {100*v/r.n:.1f}% [{100*getattr(r,m+"_lo"):.1f}, {100*getattr(r,m+"_hi"):.1f}]'
def line(*z):return '| '+' | '.join(map(str,z))+' |'
def header(*z):return [line(*z),line(*(['---']*len(z)))]
def run():
    verify(E/'results')
    m,p,h,s=[pd.read_csv(E/'results'/(x+'.csv')) for x in ['metrics','paired','coverage','changes']]
    a=['# Exploratory host comparisons','',
       'The original outcomes were already known. No confirmatory decision changes. P0 denotes P0′, SP denotes matched SVI, nested denotes matched nested sampling and published denotes the unchanged released fold. Each bracket shows a nominal 95% interval. The primary seasonal caps were 25, 25 and 12. Subsets intersect the same queues. Counts describe this catalogue. Intervals on yield and paired changes use the frozen 20,000 within-season parent draws. Precision and recall use Wilson bounds. Enrichment uses the original conservative Wilson envelope. A dash denotes undefined estimates. Subgroup intervals can be unstable or degenerate when counts are small. The CSV files record the number of usable draws for individual bootstrap quantities.','',
       'See the [exploratory Holm analysis](results/holm.json), [coverage by class](results/coverage.csv), [all metrics](results/metrics.csv), [paired changes](results/paired.csv) and [membership changes](results/changes.csv).']
    for scope in m.scope.unique():
        b=m[m.scope==scope];v=b.iloc[0]
        a+=['',f'## {scope}','','Eligible parents '+str(v.n)+', including '+str(v.ibc)+' Ibc. Coverage gives counts, rates and Wilson limits in percent.','']
        a+=header('Group','n','Associated','Ambiguous','Apparent hostless','Distance','Photo-z used','Dated SDSS used')
        for r in h[h.scope==scope].itertuples():
            a.append(line(r.class_name,r.n,*[rate(r,k) for k in ['associated','ambiguous','apparent_hostless','distance','photo_used','pre_event_spec']]))
        for k in (25,10,50):
            a+=['',f'### K = {k}','','']
            a+=header('Model','Reviews','Ibc','Precision %','Recall %','Enrichment ×','IIb','Peculiar Ia','Other Ia','Other II')
            for r in b[b.k==k].itertuples():
                a.append(line(r.arm,r.reviews,ci(r,'tp',1,0),ci(r,'precision',100),ci(r,'recall',100),ci(r,'enrichment'),*[ci(r,w,1,0) for w in ['IIb','peculiar_Ia','other_Ia','other_II']]))
            a+=['']+header('Contrast','Δ Ibc','Δ enrichment ×','Δ IIb','Δ peculiar Ia','Δ Ia')
            for r in p[(p.scope==scope)&(p.k==k)].itertuples():
                a.append(line(r.arm+' − '+r.ref,ci(r,'tp',1,0),ci(r,'enrichment'),*[ci(r,w,1,0) for w in ['IIb','peculiar_Ia','Ia']]))
            a+=['']+header('Versus P0′','Shared slots','Shared Ibc','New Ibc','Lost Ibc','Jaccard')
            for r in s[(s.scope==scope)&(s.k==k)].itertuples():
                a.append(line(r.arm,*[ci(r,w,1,0) for w in ['shared','same_ibc','added','lost']],ci(r,'jaccard')))
    with (E/'APPENDIX.md').open('xb') as stream:stream.write(('\n'.join(a)+'\n').encode())
if __name__=='__main__':run()
