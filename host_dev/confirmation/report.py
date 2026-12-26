"""Format locked estimates. Never read the model files or re-score."""
from pathlib import Path
import pandas as pd,numpy as np
C=Path('confirmation')
q,p,f,g=[pd.read_csv(C/'results'/(n+'.csv')) for n in ['queues','paired','population','availability']]
names=dict(P0='P0′',SP='SP+ SVI',SPcuts='SP+cuts',nested='SP+ nested',published='Released fold',combined='Archived combined',H3='H3')
def ci(r,name,fac=1,dec=2):
    a=[r[name+s]*fac for s in ['','_lo','_hi']]
    if any(not np.isfinite(t) for t in a):return 'undefined'
    z,l,h=[f'{t:.{dec}f}' for t in a]
    return f'{z} [{l}, {h}]'
def row(items):return '| '+' | '.join(map(str,items))+' |'
lines=['# Locked numerical appendix','',
'All brackets give nominal 95% intervals. Parent counts, known labels, and observed review slots describe the fixed roster. Intervals on yield and contamination counts use 20,000 paired resamples, precision and recall use Wilson limits, and enrichment uses the prespecified Wilson envelope. Paired changes below use ordinary bootstrap percentiles. See the [testing record](results/testing.json) for the separate ordered tests and adjusted H3 interval. Each subgroup is the intersection with the original queues. There is no subgroup reranking. The 2026 row refers only to the first half-year.','','[Full ledgers](results/queues.csv) · [All paired results](results/paired.csv) · [Eligibility](results/availability.csv) · [Gate and cut diagnostics](results/population.csv)']
for _,a in f.iterrows():
    scope=a.scope
    lines+=['',f'## {scope}','','Eligible n = %d with %d Ibc and %d controls. Base rate %.2f%% [%.2f, %.2f].'%(a.n,a.ibc,a.n-a.ibc,100*a.prevalence,100*a.low,100*a.high),'',
        'Stage | All parents, count and rate % | Ibc, count and rate %','---|---|---']
    for k,label in [('admit','Admitted'),('sparse','Sparse'),('support','Physical fit'),('pass_all','SP+ cut proxies')]:
        cells=[label]
        for end,n in [('',a.n),('_ibc',a.ibc)]:
            b=k+end
            cells.append(f'{a[b]} / {n} · {100*a[b]/n:.2f} [{100*a[b+"_lo"]:.2f}, {100*a[b+"_hi"]:.2f}]')
        lines.append(row(cells))
    for cap in [25,10,50]:
        lines+=['',f'### K = {cap}','','Arm | Reviews | Ibc | Precision % | Recall % | Enrichment × | IIb | Peculiar Ia | Other Ia | Other II','---|---|---|---|---|---|---|---|---|---']
        for _,r in q[(q.scope==scope)&(q.k==cap)].iterrows():
            lines.append(row([names[r.arm],r.reviews,ci(r,'tp',1,0),ci(r,'precision',100),ci(r,'recall',100),ci(r,'enrichment')]+[ci(r,z,1,0) for z in ['IIb','peculiar_Ia','other_Ia','other_II']]))
        lines+=['','Arm minus reference | Δ Ibc | Δ enrichment ×','---|---|---']
        for _,r in p[(p.scope==scope)&(p.k==cap)].iterrows():
            lines.append(row([names[r.arm]+' − '+names[r.ref],ci(r,'tp',1,0),ci(r,'enrichment')]))
(C/'APPENDIX.md').write_bytes(('\n'.join(lines)+'\n').encode())
