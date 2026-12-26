"""Check B's actual measurement inputs against its registered retrospective target before any scoring."""
from work import *
from scipy.stats import spearmanr

def audit(out):
    checks=[]
    def test(key,c,n):
        checks.append(dict(check=key,passed=bool(c),units=n))
        if not c:
            save(out,"checks",checks)
            raise RuntimeError("STOP: "+key)
    cols=["parent","mjd","pid","trigger","band","flux","sigma","magpsf","oid","peak_year","type","family",
          "registry_screen","label_source","source","spectrum_link","classification_utc","tns_match","unmatched_exact"]
    v=pd.read_parquet(DEV,columns=cols).sort_values(["parent","mjd","pid"])
    test("Development only",v.peak_year.le(2023).all() and v.tns_match.all(),len(v))
    age=v.mjd-v.trigger
    g=v.groupby("parent")
    t=g.first()
    fixed=["oid","peak_year","type","family","registry_screen","label_source","source",
           "spectrum_link","classification_utc","tns_match","unmatched_exact"]
    test("Unique IDs and parent attributes",t.oid.is_unique and g[fixed].nunique(dropna=False).eq(1).all().all(),len(t))
    test("One exposure per band",not v.duplicated(["parent","pid","band"]).any(),len(v))
    test("Start equals earliest retained detection",g.mjd.min().eq(t.trigger).all() and g.trigger.nunique().eq(1).all(),len(t))
    test("Fixed cutoff, 0 through 90 days",age.between(0,90).all(),len(v))
    test("Retained fields",v.band.isin([0,1]).all() and np.isfinite(v[["magpsf","mjd","trigger"]]).all().all(),len(v))
    test("At least six visits and two nights",g.size().ge(6).all() and v.assign(night=np.floor(v.mjd)).groupby("parent").night.nunique().ge(2).all(),len(t))
    names=json.loads((LADDER/"features_B.json").read_text())
    test("Exact incumbent plus ten measurement fields only",names==exp.ml.fields(False)+FEATURES,len(names))
    t["y"]=t.family.eq("Ibc").astype(int)
    t["classification_utc_available"]=t.classification_utc.notna()
    t["last"]=g.mjd.max()
    t["window"]=t["last"]-t.trigger
    saved=read(LADDER,"basic").set_index("parent").sort_index()
    test("One feature vector per parent",t.index.equals(saved.index) and set(saved)==set(FEATURES),len(t))
    for band,b in enumerate("gr"):
        q=v[v.band.eq(band)]
        h=q.groupby(["parent","mjd"],as_index=False).magpsf.median()
        s=h.groupby("parent").mjd.agg(["min","max","size"]).loc[t.index]
        best=h.sort_values(["parent","magpsf","mjd"]).drop_duplicates("parent").set_index("parent").loc[t.index]
        values=[q.groupby("parent").size(),s["size"],s["max"]-s["min"],best.magpsf,best.mjd-t.trigger]
        for key,x in zip(D["features"],values):
            name=b+"_"+key
            test("Independently reconstructed "+name,np.allclose(x.loc[t.index],saved[name],atol=1e-9,rtol=0),len(t))
    t=t.join(saved)
    test("No actual durations or peak times outside range",all(t[b+"_"+key].between(0,t.window).all()
         for b in "gr" for key in ["observed_span","brightest_day"]),len(t))
    by_parent={p:q[["mjd","band","flux","sigma","magpsf"]].to_numpy(float) for p,q in g}
    def translation(a,delta):
        c=a.copy();c[:,0]+=delta
        return list(exp.basic(c).values())
    orig=np.array([translation(a,0) for a in by_parent.values()])
    for offset in D["translation_days"]:
        moved=np.array([translation(a,offset) for a in by_parent.values()])
        test("Date shift "+str(offset)+" days",np.allclose(orig,moved,atol=1e-9,rtol=0,equal_nan=True),len(t))
    folds=[]
    for year,train,valid,purge in exp.rolling(v):
        fit=t.loc[train]
        test(str(year)+" embargo",not len(train.intersection(valid)) and fit["last"].max()<before(year)<=t.loc[valid,"trigger"].min(),len(train))
        test(str(year)+" disjoint exposure IDs",not set(v.loc[v.parent.isin(train),"pid"])&set(v.loc[v.parent.isin(valid),"pid"]),len(train))
        n=0;ok=True;start=np.inf;end=-np.inf
        for name,arr in exp.examples(by_parent,fit,year):
            n+=1
            if not len(arr):continue
            p=name.split("#")[0];w=exp.basic(arr)
            start=min(start,arr[0,0]-by_parent[p][0,0])
            end=max(end,arr[-1,0]-by_parent[p][0,0])
            ok=ok and arr[0,0]==arr[:,0].min() and arr[-1,0]<before(year) and np.allclose(
                list(w.values()),translation(arr,731),rtol=0,atol=1e-9,equal_nan=True)
        test(str(year)+" copy bounds and relative time",ok and start>=0 and end<=90 and n==3*len(train),n)
        folds.append(dict(year=year,train=len(train),train_Ibc=fit.y.sum(),validation=len(valid),Ibc=t.loc[valid,"y"].sum(),
            copies=n,earliest_copy_day=start,latest_copy_day=end,last_train=fit["last"].max(),first_valid=t.loc[valid,"trigger"].min(),boundary=before(year)))
    save(out,"folds",folds)
    save(out,"checks",checks)
    return t

def levels(q,pop,rows):
    for axis in D["axes"]:
        for val,g in q.groupby(axis,dropna=False):
            x=g[FEATURES].to_numpy(float)
            draws=np.vstack([w@x/len(x) for w in weights(len(x),SEED,REP)])
            for j,feat in enumerate(FEATURES):
                rows.append(dict(population=pop,axis=axis,level=val,feature=feat,N=len(g),Ibc=int(g.y.sum()),
                       median=np.median(x[:,j]),fragile=g.y.sum()<5,**summary(draws[:,j],3)))
def midrank(c,w):
    # Weighted midrank of every parent in an explicit with-replacement sample.
    idx=np.arange(len(w))[:,None]*(c.max()+1)+c
    sums=np.bincount(idx.ravel(),weights=w.ravel(),minlength=len(w)*(c.max()+1)).reshape(len(w),-1)
    return (sums.cumsum(1)-sums/2)[:,c]-w.shape[1]/2
def associations(q,pop,rows):
    raw=q[FEATURES].to_numpy(float)
    keys=["peak_year","registry_screen","source","spectrum_link","y","classification_utc_available","label_source"]
    codes={k:np.unique(q[k],return_inverse=True) for k in keys}
    active={k:c for k,(vals,c) in codes.items() if len(vals)==2 or (k=="peak_year" and len(vals)>1)}
    ids=[np.unique(col,return_inverse=True)[1] for col in raw.T]
    vals=[]
    for w in weights(len(q),SEED,REP):
        def scale(c):
            r=midrank(c,w)
            with np.errstate(invalid="ignore",divide="ignore"):return r/np.sqrt((w*r**2).sum(1))[:,None]
        a=np.stack([scale(c)*w for c in ids],axis=1)
        r=np.stack([scale(c) for c in active.values()],axis=1)
        vals.append(a@r.transpose(0,2,1))
    draws=np.concatenate(vals)
    for j,f in enumerate(FEATURES):
        for k,(u,c) in codes.items():
            vec=draws[:,j,list(active).index(k)] if k in active else np.array([np.nan])
            if k in active:require(np.isclose(spearmanr(c,raw[:,j]).statistic,vec[0],atol=1e-10,equal_nan=True),"Rank formula")
            rows.append(dict(population=pop,feature=f,axis=k,N=len(q),Ibc=int(q.y.sum()),levels=" / ".join(map(str,u)),
                **summary(vec,3)))

def execute(out):
    t=audit(out)
    dev=t[t.peak_year.isin(YEARS)]
    m=dev[dev.unmatched_exact]
    require(len(m)==397 and m.y.sum()==51 and len(dev)==4285 and dev.y.sum()==206,"Target changed")
    means=[];rho=[];summary_rows=[]
    for name,g in [("matched",m),("full",dev),("diagnostic",t[t.peak_year.eq(2019)])]:
        levels(g,name,means)
        associations(g,name,rho)
        summary_rows.append(dict(population=name,N=len(g),Ibc=int(g.y.sum()),earliest_trigger=g.trigger.min(),
                    max_days=g.window.max(),label_sources=" / ".join(g.label_source.unique()),
                    classified_times=rate(g.classification_utc_available.sum(),len(g)),spectrum_links=rate(g.spectrum_link.sum(),len(g))))
    save(out,"population",summary_rows)
    save(out,"feature_groups",means);save(out,"associations",rho)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pd.DataFrame(rho).query("population=='matched'").pivot(index="feature",columns="axis",values="summary").to_string())
    print("Source and selection interpretation required before release")
if __name__=="__main__":
    with run("leakage") as out:execute(out)
