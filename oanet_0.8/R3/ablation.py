"""Fixed B diagnostics only. No alternative models or scores are persisted."""
from robust import *
from trainseeds import train,configs
def views(q):
    yield "all",q
    yield "failed",q[q.bands.lt(2)]
    yield "fitted",q[q.bands.eq(2)]
def decomposition(q):
    a,b=flag(q,"raw"),flag(q,"ref")
    rows=[]
    for group,g in views(q):
        keep,prev=a.loc[g.index],b.loc[g.index]
        l=keep&~prev;d=prev&~keep
        rows.append(dict(group=group,**contrast(g,matrix(g)),original_slots=int(prev.sum()),B_slots=int(keep.sum()),
          original_hits=int(g.y[prev].sum()),B_hits=int(g.y[keep].sum()),common=int((keep&prev).sum()),common_hits=int(g.y[keep&prev].sum()),
          gained_slots=int(l.sum()),gained_hits=int(g.y[l].sum()),lost_slots=int(d.sum()),lost_hits=int(g.y[d].sum()),
          original_recall=rate(g.y[prev].sum(),g.y.sum()),B_recall=rate(g.y[keep].sum(),g.y.sum())))
    return rows
def predict(model,val,cols,v,yr,rep=100):
    # Perform a paired swap of both bands with the same permutation for each recipient.
    data=val[cols].to_numpy(float)
    ix=[cols.index(b+"_"+D["features"][v]) for b in "gr"]
    groups=[np.where(val.bands.to_numpy()==i)[0] for i in range(3)]
    stack=[]
    for j in range(rep):
        rng=np.random.default_rng([SEED,v,j,yr])
        x=data.copy()
        for g in groups:
            x[np.ix_(g,ix)]=data[np.ix_(rng.permutation(g),ix)]
        stack.append(x)
    return exp.quantize(model.predict(np.vstack(stack),num_threads=1)).reshape(rep,len(val)).T
def execute(out):
    z,dev,m=inputs()
    t,x,tables=exp.prepare(out)
    params=configs()
    cols=exp.columns(["B"])
    fits={}
    for yr in YEARS:
        _,validation=exp.ml.sets(x,yr)
        model=exp.ml.train_model(tables[yr],cols,params[yr],"Ibc")
        scores=exp.quantize(model.predict(validation[cols].to_numpy(float),num_threads=1))
        require(np.array_equal(scores,z.loc[validation.index,"raw"]),"Exact B before diagnosis")
        fits[yr]=model
    save(out,"decomposition",decomposition(m))
    def calc(q):
        keep=flag(q)
        return {name:(point(g,"raw"),int(g.y[keep.loc[g.index]].sum())) for name,g in views(q)}
    initial=calc(m)
    ab=[];pr=[];detail=[]
    for i,k in enumerate(D["features"]):
        exclude=[b+"_"+k for b in "gr"]
        reduced=[c for c in cols if c not in exclude]
        require(len(reduced)==len(cols)-2,"Feature group")
        omitted=pd.concat([train(SEED,x,tables,reduced,yr,params[yr]) for yr in YEARS]).reindex(m.index)
        require(omitted.notna().all(),"All parents scored")
        temp=m.assign(ref=omitted)
        selections=flag(temp,"ref")
        for group,g in views(temp):
            ab.append(dict(feature=k,group=group,**contrast(g,matrix(g)),B_hits=initial[group][1],
                omitted_hits=int(g.y[selections.loc[g.index]].sum()),omitted_slots=int(selections.loc[g.index].sum())))
        ab.append(dict(feature=k,group="primary",**contrast(temp,strat(temp))))
        swap=pd.DataFrame(index=m.index,columns=range(D["permutations"]),dtype=float)
        for yr,g in m.groupby("fold"):
            val=x.loc[g.index].assign(bands=g.bands)
            swap.loc[g.index,:]=predict(fits[yr],val,cols,i,yr,D["permutations"])
        require(swap.notna().all().all(),"All permutations")
        arr={grp:[] for grp in initial}
        for j in swap.columns:
            vals=calc(m.assign(raw=swap[j]))
            for group,(ap,hits) in vals.items():
                change=initial[group][0]-ap;dy=initial[group][1]-hits
                arr[group].append((change,dy))
                detail.append(dict(feature=k,group=group,permutation=j,AP_loss=change,hit_loss=dy))
        for group,g in views(m):
            w=np.array(arr[group])
            def domain(d):
                return ci(d.mean(),*np.quantile(d,[.025,.975]))
            pr.append(dict(feature=k,group=group,N=len(g),Ibc=int(g.y.sum()),permutations=len(w),
                AP_loss=domain(w[:,0]),hit_loss=domain(w[:,1]),average_AP_loss=w[:,0].mean(),average_hit_loss=w[:,1].mean()))
        print(k,"checked",flush=True)
    save(out,"ablation",ab);save(out,"permutation",pr);save(out,"permutation_draws",detail)
if __name__=="__main__":
    with run("explanation") as out:execute(out)
