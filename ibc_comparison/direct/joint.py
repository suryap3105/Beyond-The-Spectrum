"""Measure sensitivity to library composition using one reference set for both panels."""
import specificity as sp
import hydrogen as h
from hydrogen import HERE,np,pd,refs,BALMER,match,threadpool_limits,roc_auc_score
def main():
    first,a,_=sp.raw()
    sp.HERE=HERE/'challenge'
    other,b,_=sp.raw()
    assert not set(x['name'].lower() for x in first)&set(x['name'].lower() for x in other)
    exclude=a|b|set(pd.read_csv(HERE/'challenge/target.csv').ref)
    f,X=refs(exclude)
    assert not set(f.ref)&exclude
    f.to_csv(HERE/'shared_references.csv',index=False)
    print(f.drop_duplicates('ref').species.value_counts().to_dict(),flush=True)
    raw=[];summary=[]
    for name,block in [('first_panel',first),('challenge',other)]:
        for key in ['first','later']:
            cases=[r for r in block if key in r]
            sig=np.array([r[key] for r in cases])
            z=np.array([r['species']=='IIb' for r in cases])
            for tag,mask in [('balmer',BALMER),('outside',~BALMER),('full',np.ones_like(BALMER))]:
                res=match(f,X,sig,mask,2.4)
                u=res.IIb_margin.to_numpy()
                rng=np.random.default_rng(194)
                i=rng.choice(np.flatnonzero(z),(4000,z.sum()))
                j=rng.choice(np.flatnonzero(~z),(4000,(~z).sum()))
                d=u[i][:,:,None]-u[j][:,None,:]
                lo,hi=np.quantile(((d>0)+.5*(d==0)).mean(axis=(1,2)),[.025,.975])
                summary.append(dict(panel=name,epoch=key,region=tag,IIb=z.sum(),Ibc=(~z).sum(),
                         auc=roc_auc_score(z,u),lo=lo,hi=hi,IIb_flag=(z&(u>0)).sum(),Ibc_flag=(~z&(u>0)).sum()))
                for r,v,k in zip(cases,u,res.nearest):raw.append(dict(panel=name,epoch=key,region=tag,name=r['name'],
                         days=r['days'] if key=='later' else 0,truth=r['species'],margin=v,nearest=k))
    pd.DataFrame(raw).to_csv(HERE/'shared_scores.csv',index=False)
    pd.DataFrame(summary).to_csv(HERE/'shared_metrics.csv',index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

