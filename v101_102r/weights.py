"""Fit-local population contrasts. No assessment parent affects a weight."""
from measure import *
def sampling(h,ids,pop):
    v=h.iloc[ids]
    orig=v.original.values
    y=v.truth.map(B.codes).to_numpy(int)
    q=v.Q_D.to_numpy(int)
    era=np.digitize(v.era,[2020,2022,2023])
    group=v.source.values
    pick=np.ones(len(ids),bool)
    if pop=="original":pick=orig
    elif pop=="dated":pick=v.dated.values
    elif pop=="spectra":pick=group!="secondary"
    elif pop.startswith("no_"):pick=group!={"controls":"random"}.get(pop[3:],pop[3:])
    outcome=[]
    if pop=="matched":
        # Retain the original population. Match added Ibc to new controls, with replacement.
        pick=orig|((y==2)&~orig)
        cov=np.column_stack([v.era.to_numpy(float)/2,np.log1p(v.nights),v.peak_mag,np.log1p(v.peak_snr)])
        counts=np.zeros(len(v),int)
        for a in np.flatnonzero(~orig&(y==2)):
            for cl,n in [(0,2),(1,1)]:
                u=np.flatnonzero(~orig&(y==cl)&(q==q[a])&(abs(v.era.values-v.era.values[a])<=1))
                chosen=u[np.argsort(((cov[u]-cov[a])**2).sum(1),kind='stable')[:n]]
                counts[chosen]+=1
                outcome.append(dict(case=h.index[ids[a]],klass=B.CL[cl],wanted=n,found=len(chosen),
                          controls="|".join(h.index[ids[chosen]])))
        pick=pick|(counts>0)
    w=np.ones(len(v),float)
    inv=np.where(group=="random",1/v.request_probability.values,1.)
    assert np.isfinite(inv).all()
    if pop=="matched":w=np.maximum(w,np.minimum(counts,5))
    rake=pop=="survey" or pop.startswith("no_")
    if rake:w*=np.clip(inv,1,5)
    w[~pick]=0.
    c=y*2+q
    if pop in ["preserve","spectra","matched"] or rake:
        if rake:
            # Restore class-by-era, quality and depth distributions. Positive smoothing retains rare strata.
            for _ in range(12):
                for label in [y*4+era,y*3+np.digitize(v.nights,[6,20]),c]:
                    goal=np.bincount(label[orig],minlength=12)
                    mass=np.bincount(label,weights=w,minlength=12)
                    w*=((goal+.5)/(mass+.5))[label]
                w[pick]=np.clip(w[pick],.025,5.)
        m=np.bincount(c,weights=w,minlength=6)
        target=np.bincount(c[orig],minlength=6)
        w*=(target/np.maximum(m,1e-12))[c]
    goal=np.sqrt(np.bincount(y[orig],minlength=3))
    w*=(goal/np.bincount(y,weights=w,minlength=3))[y]
    assert np.allclose(np.bincount(y,weights=w,minlength=3),goal)
    keep=w>0;w/=w[keep].mean()
    ledger=[]
    for cl in range(3):
        for sub in [-1,0,1]:
            m=(y==cl)&keep&((q==sub) if sub>=0 else True)
            if not m.any():continue
            ref=(y==cl)&orig&((q==sub) if sub>=0 else True)
            entry=dict(label=B.CL[cl],well=sub,n=sum(m),effective=w[m].sum()**2/(w[m]@w[m]),
                  clipped_request=sum(m&(inv>5)) if rake else 0,maximum=w[m].max(),minimum=w[m].min(),
                  sparse=np.average(q[m]==0,weights=w[m]),unique=len(set(ids[m])))
            for field in ["nights","era","peak_snr","peak_mag","has_proxy"]:
                a=v[field].to_numpy(float)
                if field in ["nights","peak_snr"]:a=np.log1p(a)
                var=np.sqrt((np.var(a[ref])+np.var(a[m]))/2)
                entry[field+"_smd"]=(np.average(a[m],weights=w[m])-np.mean(a[ref]))/var if var>0 else np.nan
            ledger.append(entry)
    return ids[keep],w[keep],ledger,outcome
def roles(h,k,rep=-1):
    a=h.fold.values;clean=h.clean.values;cal=h.calibration.values;dated=h.dated.values
    ids=[np.flatnonzero(m&clean) for m in [((a==(k+1)%5)|(a==(k+2)%5)),(a==(k+3)%5)&cal&dated,
                            (a==(k+3)%5)&~cal&dated,a==k]]
    assert len(set(np.concatenate(ids)))==sum(map(len,ids))
    if rep>=0:
        rng=np.random.default_rng(101231+rep)
        def bag(x):
            groups=h.iloc[x].groupby(["source","truth","Q_D","fold"]).indices
            return np.sort(np.concatenate([rng.choice(x[v],len(v)) for v in groups.values()]))
        ids=list(map(bag,ids))
    return ids
