"""Budget, selective coverage, reliability and score distributions. No refitting."""
from contest import *
from protocol import reliability
from g4_amendment import calibration_losses
MODELS=["original",*D["order"]]

def load_arms(folder):
    return {m:read(folder,"predictions_"+m).set_index("parent",verify_integrity=True).sort_index() for m in MODELS}
def status(z):
    yield "all",z
    yield "failed",z[z.bands.lt(2)]
    yield "fitted",z[z.bands.eq(2)]
    yield "neither",z[z.bands.eq(0)]
    yield "one",z[z.bands.eq(1)]

def forecast_audit(z,meta,loss,bins,dist):
    q=z[z.covered]
    info=dict(**meta,N=len(z),Ibc=int(z.y.sum()),scored=len(q),scored_Ibc=int(q.y.sum()))
    if not len(q):
        for kind in ("raw","platt"):
            row=dict(**info,output=kind)
            loss.append(dict(**row,Brier="undefined",ECE="undefined"))
            dist.append(dict(**row,distinct=0))
            for i in range(10):bins.append(dict(**row,bin=i,n=0,positive=0))
        return
    y=q.y.to_numpy(int)
    for kind in ("raw","platt"):
        row=dict(**info,output=kind)
        p=q[kind].to_numpy(float)
        draws=[]
        for w in weights(len(y),SEED,REP):
            estimates=calibration_losses(y,p,w)
            draws.append(np.column_stack([estimates["Brier"],estimates["ECE"],(w@p)/len(y)]))
        b,e,av=map(summary,np.vstack(draws).T)
        loss.append(dict(**row,Brier=b["summary"],ECE=e["summary"],brier=b["value"],ece=e["value"],
            brier_low=b["low"],brier_high=b["high"],ece_low=e["low"],ece_high=e["high"],valid=b["valid"]))
        levels=q[kind].value_counts()
        dist.append(dict(**row,mean=av["summary"],distinct=len(levels),largest_block=levels.max(),
           tied=int(levels[levels>1].sum()),**dict(zip(["min","p05","p25","median","p75","p95","max"],np.quantile(p,[0,.05,.25,.5,.75,.95,1])))))
        for record in reliability(y,p).to_dict("records"):
            bins.append(dict(**row,**record))
def decisions(q,model,pop,edges,members):
    called=pd.Series(False,index=q.index)
    offered=pd.Series(False,index=q.index)
    for yr,g in q.groupby("fold"):
        eligible=g[g.covered]
        # Use only real scores. Queue referrals as a single unordered group after all scored parents.
        take,bound=selection(eligible,"raw",K)
        called.loc[eligible.index]=take
        abstain=g[~g.covered]
        if len(eligible)==take.sum() and len(g)<=K:offered.loc[abstain.index]=True
        for tag,(first,last,block) in bound.items():
            for col,s in status(eligible):
                affected=s.index.isin(block.index)
                edges.append(dict(model=model,population=pop,fold=yr,edge=tag,group=col,N=len(s),Ibc=int(s.y.sum()),
                    reviewed=int(take.sum()),unused=K-int(take.sum()),rank_first=first,rank_last=last,
                    score=block.raw.iloc[0] if len(block) else None,block_size=len(block),within_group=int(affected.sum()),
                    tied_mass=int(affected.sum()) if len(block)>1 else 0,share=show(affected.sum(),len(s)),
                    crossing=first is not None and first<=K<last))
    members.append(q[["fold","y","bands","covered"]].assign(model=model,population=pop,call=called,
       referral=~q.covered,offered=offered).reset_index())
    return called,offered
def budgets(z,model,budget,edges,members):
    for pop,q in groups(z):
        called,offered=decisions(q,model,pop,edges,members)
        for yr,s in [("pooled",q),*q.groupby("fold")]:
            for group,g in [*status(s),("covered",s[s.covered]),("flagged",s[s.registry_screen]),("unflagged",s[~s.registry_screen])]:
                k=K*g.fold.nunique() if group in ["all","covered"] else None
                flags=called.loc[g.index]
                y=g.y.to_numpy()
                c=g.covered
                stats=metric(y,flags.to_numpy(),k)
                referral=int((~c).sum()); planned=int(offered.loc[g.index].sum())
                demand=int(flags.sum()+referral)
                excess=sum(max(0,int((flags.loc[h.index]|~h.covered).sum())-K) for _,h in g.groupby("fold")) if group=="all" else None
                budget.append(dict(model=model,population=pop,fold=yr,group=group,**stats,
                    covered=int(c.sum()),covered_Ibc=int(g.y[c].sum()),coverage=show(c.sum(),len(g)),
                    Ibc_coverage=show(g.y[c].sum(),g.y.sum()),control_coverage=show((c&g.y.eq(0)).sum(),g.y.eq(0).sum()),
                    referrals=referral,referral_Ibc=int(g.y[~c].sum()),offered=planned,unserved=referral-planned,
                    requested=demand,above_seasonal_limit=excess,actual_slots_assigned=int(flags.sum()+planned)))
def execute(source,out):
    arms=load_arms(source)
    budget=[];edges=[];members=[];dist=[];loss=[];bins=[]
    for model,z in arms.items():
        print("Reviewing",model,flush=True)
        budgets(z,model,budget,edges,members)
        for pop,yr,g in slices(z):
            for group,q in status(g):
                forecast_audit(q,dict(model=model,population=pop,fold=yr,group=group),loss,bins,dist)
    save(out,"budget",budget)
    save(out,"boundaries",edges)
    save(out,"decisions",pd.concat(members))
    save(out,"calibration",loss)
    save(out,"reliability",bins)
    save(out,"distributions",dist)
    print(pd.DataFrame(budget).query("population=='matched' and fold=='pooled' and group=='all'").to_string(index=False))
if __name__=="__main__":
    with run("diagnostics") as out:execute(OUT/"ladder",out)
