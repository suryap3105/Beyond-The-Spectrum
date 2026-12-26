"""Separate, less famous historical objects. Score with every target removed from the library."""
import benchspec
import specificity
import hydrogen as h
from hydrogen import HERE,pd,np,re,threadpool_limits,roc_auc_score,match,BALMER
import sys
TARGET=HERE/'challenge'
TARGET.mkdir(exist_ok=True)
(TARGET/'spectra').mkdir(exist_ok=True)
def roster():
    a=pd.read_csv(HERE/'template_names.csv').drop_duplicates('ref')
    a=a[a.ref.str.match(r'sn20(?:0[0-9]|1[0-4])[a-z]+$')]
    picks=[]
    for family,n in [('IIb',12),('Ibc',32)]:
        picks.append(a[a.species.eq(family)].sort_values('ref').sample(n,random_state=814))
    p=pd.concat(picks)
    p.to_csv(TARGET/'target.csv',index=False)
    return p
def download():
    p=roster()
    benchspec.DEST=TARGET/'spectra'
    names=[v.upper() if len(v)==5 else v for v in p.ref.str[2:]]
    with benchspec.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(benchspec.get,names))
def score():
    targets=roster()
    h.HERE=TARGET
    specificity.HERE=TARGET
    rows,signals,aliases=h.historical()
    assert set(r['name'].lower() for r in rows)<=set(targets.ref)
    pd.DataFrame(rows).to_csv(TARGET/'per_spectrum.csv',index=False)
    data,aliases2,t=specificity.raw()
    # Use a single reduced library for this entire panel, excluding all requested names.
    exclude=set(targets.ref)|aliases|aliases2
    f,X=h.refs(exclude)
    assert set(f.ref).isdisjoint(exclude)
    f.to_csv(TARGET/'reference.csv',index=False)
    print('library',f.drop_duplicates('ref').species.value_counts().to_dict(),'usable',len(data),flush=True)
    summary=[]
    detail=[]
    for key,paired in [('first',False),('first',True),('later',True)]:
        subset=[r for r in data if not paired or 'later' in r]
        y=np.array([r['species']=='IIb' for r in subset])
        assert y.any() and not y.all()
        sig=np.asarray([r[key] for r in subset])
        for tag,mask in [('balmer',BALMER),('outside',~BALMER),('full',np.ones_like(BALMER))]:
            m=match(f,X,sig,mask,2.4)
            scores=m.IIb_margin.to_numpy()
            summary.append(dict(epoch=key,paired=paired,area=tag,IIb=y.sum(),Ibc=(~y).sum(),
                      auc=roc_auc_score(y,scores),IIb_above_zero=(y&(scores>0)).sum(),Ibc_above_zero=(~y&(scores>0)).sum()))
            for r,score in zip(subset,scores):detail.append(dict(epoch=key,paired=paired,area=tag,name=r['name'],
                      gap=r.get('days') if key=='later' else 0,species=r['species'],score=score))
    pd.DataFrame(summary).to_csv(TARGET/'results.csv',index=False)
    pd.DataFrame(detail).to_csv(TARGET/'scores.csv',index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if '--download' in sys.argv:download()
        else:score()

