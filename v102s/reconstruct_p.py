from common_p import *
from fit_p import bank,summary_grid,summarize,FIELDS
def masknight(i,d,lim,dust,grid,feat):
    # Choose using observation times and filters only. Remove the entire night, always preserving discovery.
    stamps=np.floor(d[:,0]);rng=np.random.default_rng(102799+i)
    for date in rng.permutation(np.unique(stamps)[1:]):
        kept=d[stamps!=date]
        if not B.usable(kept):continue
        for j in rng.permutation(np.where(stamps==date)[0]):
            t,b,f,e=d[j]
            band=kept[kept[:,1]==b]
            if not len(band) or not (band[:,2]>=3*band[:,3]).any():continue
            band=band[band[:,0].argsort()]
            interp=np.interp(t,band[:,0],band[:,2])
            near=band[abs(band[:,0]-t).argmin(),2]
            v=kept.copy();v[:,0]-=d[0,0]
            r=summarize(v,lim,dust,grid,feat,(t-d[0,0],int(b)))
            return dict(i=i,night=date,observed=f,error=e,band=int(b),nearest=near,linear=interp,
                interior=band[0,0]<t<band[-1,0],gap=min(abs(t-band[:,0])),scale=band[:,2].max(),
                unbounded=r[0][1],censored=r[1][1],sigma=r[1][2],nlimit=len(lim))
def run(mode):
    p=dict(np.load(R/'base.npz'));g=bank();feat=summary_grid(g)
    cs=joblib.load(R/'curves.joblib');lim=joblib.load(R/'limits.joblib')
    gr=p['gr'].copy();ok=p['ok'].copy()
    f=np.full((2,len(cs),len(FIELDS)),np.nan)
    counts=np.zeros((len(cs),6));tests=[]
    for i,(d,l,t,ebv) in enumerate(zip(cs,lim,p['trig'],p['dust'])):
        if not ok[i]:continue
        d=d.copy()
        assert abs(d[0,0]-t)<1e-6 and np.all(l[:,0]<0) and np.all(l[:,0]>=-60)
        if mode=='main':
            if i<N:
                row=masknight(i,d,l,ebv,g,feat)
                if row:tests.append(row)
        elif mode=='day30':
            d=d[d[:,0]<=t+30]
        elif mode=='stress':
            rng=np.random.default_rng(102559+i)
            stamps=np.floor(d[:,0]);dates=np.unique(stamps)
            keep=np.r_[dates[0],dates[1:][rng.random(len(dates)-1)>=.3]]
            d=d[np.isin(stamps,keep)]
            # Per-band common perturbation plus independent reported noise. Preserve the actual trigger.
            common=rng.normal(size=2)*.5
            noise=rng.normal(size=len(d))+common[d[:,1].astype(int)]
            d[1:,2]+=noise[1:]*d[1:,3]
            l=l[rng.uniform(size=len(l))>=.3]
        else:raise ValueError(mode)
        if mode!='main':
            ok[i]=B.usable(d)
            gr[i]=B.summarize(d,ebv) if ok[i] else np.nan
            if not ok[i]:continue
        d[:,0]-=t
        a,b=summarize(d,l,ebv,g,feat)
        f[0,i]=a[0];f[1,i]=b[0]
        for c in range(2):
            v=l[l[:,1]==c]
            counts[i,c]=len(v)
            if len(v):
                counts[i,2+c]=-v[:,0].max()
                counts[i,4+c]=27.5-2.5*np.log10(v[:,2].min())
            else:counts[i,2+c]=counts[i,4+c]=np.nan
        if i%1000==0:print(mode,i,flush=True)
    assert np.array_equal(np.isfinite(f[1,:,0]),ok)
    assert np.allclose(f[0,counts[:,:2].sum(1)==0],f[1,counts[:,:2].sum(1)==0],equal_nan=True)
    if mode=='main':
        dump(pd.DataFrame(tests),'hidden_nights')
        for k,name in enumerate(['unbounded','censored']):
            pd.DataFrame(f[k],index=pd.Index(p['ids'],name='object_id'),columns=FIELDS).to_csv(R/(name+'.csv.gz'),compression={'method':'gzip','mtime':0})
    np.savez_compressed(R/(mode+'.npz'),fit=f,counts=counts,ok=ok,gr=gr,ids=p['ids'],names=FIELDS)
    print(mode,'supported',ok[:N].sum(),ok[N:].sum(),'hidden',len(tests),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:] or ['main','day30','stress']:run(mode)
