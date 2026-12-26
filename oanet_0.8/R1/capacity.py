"""Review whole tied blocks, separately by season. Input scores stay fixed."""
from base import *
from scipy.stats import norm
from functools import lru_cache
from transfer import pair

@lru_cache(None)
def limits(x,n):return wilson(x,n)
def show(x,n,scale=100):
    if not n:return "undefined"
    lo,hi=limits(int(x),int(n))
    return f"{x/n*scale:.2f} [{lo*scale:.2f}, {hi*scale:.2f}]"
def metric(y,called,slots=None):
    tp=int(y[called].sum()); n=len(y);p=int(y.sum()); q=int(called.sum())
    return dict(N=n,Ibc=p,reviewed=q,TP=tp,FP=q-tp,FN=p-tp,fragile=tp<5 or p<5,
        precision_pct=show(tp,q),recall_pct=show(tp,p),Ibc_per_100_reviewed=show(tp,q),
        slots=slots,unused=None if slots is None else slots-q,Ibc_per_100_slots=show(tp,slots) if slots else None)

def blocks(z,key):
    s=z[key].to_numpy()
    order=np.argsort(-s,kind="stable")
    cut=np.r_[0,np.where(np.diff(s[order])!=0)[0]+1,len(z)]
    return order,cut

def selection(z,key,k):
    ix,cuts=blocks(z,key)
    end=np.searchsorted(cuts,k,side="right")-1
    called=np.zeros(len(z),bool);called[ix[:cuts[end]]]=True
    at=np.searchsorted(cuts,k,side="left")
    edge={}
    for tag,i in [("nominal",at),("last_included",end),("first_excluded",end+1)]:
        if not 0<i<len(cuts):
            edge[tag]=(None,None,z.iloc[:0]);continue
        a,b=cuts[i-1:i+1]
        edge[tag]=(int(a+1),int(b),z.iloc[ix[a:b]])
    return called,edge

def support(z):
    return [("all",z),("failed",z[z.bands.lt(2)]),("fitted",z[z.bands.eq(2)]),
            ("neither",z[z.bands.eq(0)]),("one",z[z.bands.eq(1)])]

def points(scope,season,z,key):
    order,cuts=blocks(z,key)
    end=cuts[1:]
    y=z.y.to_numpy()[order]; s=z[key].to_numpy()[order]
    tp=np.cumsum(y)[end-1]
    df=pd.DataFrame(dict(population=scope,fold=season,arm=key,N=len(z),Ibc=int(y.sum()),size=np.diff(cuts),
        cutoff=s[end-1],reviewed=end,TP=tp))
    return df

def add_intervals(df):
    df["FP"]=df.reviewed-df.TP
    z=norm.ppf(.975)
    for tag,col in (("precision","reviewed"),("recall","Ibc")):
        n=df[col].replace(0,np.nan);p=df.TP/n
        center=(p+z*z/(2*n))/(1+z*z/n)
        half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        df[tag]=p;df[tag+"_low"]=(center-half).clip(0,1);df[tag+"_high"]=(center+half).clip(0,1)
    df["fragile"]=df.Ibc.lt(5)|df.TP.lt(5)
    return df

def path(pop,z,key):
    caps=np.arange(1,z.groupby("fold").size().max()+1)
    reviewed=np.zeros_like(caps);true=np.zeros_like(caps)
    for _,s in z.groupby("fold"):
        order,cuts=blocks(s,key)
        got=cuts[np.searchsorted(cuts,caps,side="right")-1]
        reviewed+=got
        true+=np.r_[0,s.y.to_numpy()[order].cumsum()][got]
    return pd.DataFrame(dict(population=pop,arm=key,N=len(z),Ibc=z.y.sum(),K=caps,reviewed=reviewed,TP=true))

def paired_ap(z):
    v=[]
    for w in weights(len(z),SEED,NBOOT):
        a,b,_=pair(z,w)
        v.append(np.column_stack([a.sum(1),b.sum(1),(a-b).sum(1)]))
    arr=np.concatenate(v)
    return [dict(arm=k,**estimate(col)) for k,col in zip(("augmented","baseline","difference"),arr.T)]

def execute(out):
    t,full,matched=development()
    costs=[];edge=[];scores=[];curves=[];paths=[];members=[];large=[];ranks=[]
    for pop,z in (*scopes(full,matched),("diagnostic",t[t.fold.eq(2019)])):
        diagnostic=pop=="diagnostic"
        for season,q in z.groupby("fold"):
            for key in C["arms"]:
                for status,g in support(q):
                    f=g[key].value_counts()
                    ties=f[f.gt(1)]
                    scores.append(dict(population=pop,fold=season,arm=key,status=status,N=len(g),Ibc=int(g.y.sum()),distinct=len(f),
                         blocks=len(ties),tied=int(ties.sum()),largest=ties.max() if len(ties) else 0,share=show(ties.sum(),len(g))))
                curves.append(points(pop,season,q,key))
        if diagnostic:continue
        for scope,g in [("pooled",z),*z.groupby("fold")]:
            for r in paired_ap(g):ranks.append(dict(population=pop,fold=scope,N=len(g),Ibc=int(g.y.sum()),**r))
        for key in C["arms"]:
            curves.append(points(pop,"pooled",z,key)); paths.append(path(pop,z,key))
            for k in C["caps"]:
                assigned=pd.Series(False,index=z.index)
                for season,q in z.groupby("fold"):
                    take,edges=selection(q,key,k)
                    assigned.loc[q.index]=take
                    for tag,(lo,hi,group) in edges.items():
                        for st,part in support(q):
                            hit=part.index.isin(group.index)
                            edge.append(dict(population=pop,fold=season,arm=key,K=k,edge=tag,subgroup=st,N=len(part),Ibc=int(part.y.sum()),
                                 score=float(group[key].iloc[0]) if len(group) else None,rank_first=lo,rank_last=hi,block_size=len(group),
                                 within_group=int(hit.sum()),tied_mass=int(hit.sum()) if len(group)>1 else 0,
                                 group_mass_pct=show(hit.sum(),len(part)),Ibc_at_edge=int(part.y[hit].sum()),
                                 crossing=lo is not None and lo<=k<hi,reviewed=int(take.sum()),unused=k-int(take.sum())))
                    members.extend(dict(population=pop,fold=season,arm=key,K=k,parent=i,reviewed=bool(b)) for i,b in zip(q.index,take))
                for season,q in [("pooled",z),*z.groupby("fold")]:
                    for label,a in [*support(q),("registry",q[q.registry_screen]),("no_registry",q[~q.registry_screen])]:
                        slots=k*q.fold.nunique() if label=="all" else None
                        costs.append(dict(population=pop,fold=season,arm=key,K=k,status=label,
                            **metric(a.y.to_numpy(),assigned.loc[a.index].to_numpy(),slots)))
                    if pop=="full" and key=="final_raw" and season!="pooled":
                        ix,ends=blocks(q,key)
                        for j in np.flatnonzero(np.diff(ends)==177):
                            first,last=ends[j]+1,ends[j+1]
                            part=q.iloc[ix[first-1:last]]
                            large.append(dict(fold=season,N=len(q),Ibc=int(q.y.sum()),K=k,rank_first=first,rank_last=last,
                                score=float(part[key].iloc[0]),size=len(part),mass_pct=show(len(part),len(q)),Ibc_in_block=int(part.y.sum()),
                                fitted=int(part.bands.eq(2).sum()),reviewed_in_block=int(assigned.loc[part.index].sum())))
    save(out,"budget",costs);save(out,"distinct",scores);save(out,"boundary",edge)
    save(out,"decisions",members);save(out,"block177",large);save(out,"ranking",ranks)
    save(out,"pr_curves",add_intervals(pd.concat(curves,ignore_index=True)))
    save(out,"seasonal_path",add_intervals(pd.concat(paths,ignore_index=True)))
    print(pd.DataFrame(costs).query("fold=='pooled' and status=='all'").to_string(index=False))
    print(large)

if __name__=="__main__":
    with run("capacity") as out:execute(out)
