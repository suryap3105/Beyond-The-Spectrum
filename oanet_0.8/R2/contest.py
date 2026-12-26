"""Registered A, B and selective C ladder. No threshold or label learning on validation parents."""
from experiment import *
from metrics import ranks
from g4_amendment import calibration_decision

def groups(z):
    dev=z[z.fold.isin(D["years"])]
    yield "matched",dev[dev.unmatched_exact]
    yield "full",dev
def slices(z):
    for pop,g in groups(z):
        yield pop,"pooled",g
        for year,q in g.groupby("fold"):yield pop,str(year),q
    yield "diagnostic","2019",z[z.fold.eq(2019)]
def summary(a):
    valid=a[1:][np.isfinite(a[1:])]
    supported=len(valid)>=D["minimum_valid"] and np.isfinite(a[0])
    lo99,lo,hi,hi99=np.quantile(valid,[.005,.025,.975,.995]) if supported else (np.nan,)*4
    return dict(value=a[0],low=lo,high=hi,low99=lo99,high99=hi99,valid=len(valid),summary=ci(a[0],lo,hi),
        direction="unsupported" if not supported else "higher" if lo>0 else "lower" if hi<0 else "inconclusive")
def pair(g,seed):
    y=g.y.to_numpy(int)
    # Sentinel exists inside AP only. These parents never enter a probability calculation.
    s=[g[c].fillna(-1.).to_numpy() for c in ("raw","ref")]
    return np.vstack([np.column_stack([ranks(y,v,w,"AP") for v in s]) for w in weights(len(g),seed,REP)])
def contrast(name,ref,z,base):
    require(z.index.equals(base.index) and z.y.equals(base.y),"Parent alignment")
    t=z.assign(ref=base.raw)
    rows=[]
    def report(pop,year,kind,g,arr):
        a,b=arr.T
        for key,value in (("candidate",a),("reference",b),("difference",a-b)):
            rows.append(dict(model=name,reference=ref,population=pop,fold=year,analysis=kind,N=len(g),Ibc=int(g.y.sum()),
                             metric=key,**summary(value)))
    for pop,year,g in slices(t):
        report(pop,year,"pooled",g,pair(g,SEED))
        if name=="C" and len(g[g.covered]):
            q=g[g.covered]
            report(pop,year,"covered",q,pair(q,SEED))
        if pop=="matched" and year=="pooled":
            strat=0.
            for flag,num in [(False,9),(True,42)]:
                q=g[g.registry_screen.eq(flag)]
                require(q.y.sum()==num,"Stratum size")
                arr=pair(q,SEED+1+int(flag))
                report(pop,year,"flagged" if flag else "unflagged",q,arr)
                strat=strat+arr*(num/51)
            report(pop,year,"primary",g,strat)
    df=pd.DataFrame(rows)
    p=df.query("population=='matched' and fold=='pooled' and metric=='difference'").set_index("analysis")
    keep=all(p.loc[k,"direction"]=="higher" for k in ["primary","pooled"])
    record=dict(model=name,reference=ref,primary=p.loc["primary","summary"],pooled=p.loc["pooled","summary"],
                primary_valid=int(p.loc["primary","valid"]),pooled_valid=int(p.loc["pooled","valid"]),keep=keep,
                retained=name if keep else ref)
    return df,record

def execute(out):
    t,x,tables=prepare(out)
    a=incumbent(t,x,tables,out)
    arms={"original":a};champ="original";changes=[]
    records=[];stats=[]
    for name in D["order"]:
        ref=arms[champ]
        raw=ref.raw.where(ref.bands.eq(2)) if name=="C" else ranker(name,changes+[name],x,tables,out)
        arm=forecasts(t,x,raw,name,out)
        arms[name]=arm
        table,decision=contrast(name,champ,arm,ref)
        stats.append(table);records.append(decision)
        if decision["keep"]:
            champ=name
            if name!="C":changes.append(name)
        write(out/("step_"+name+".json"),json.dumps(decision,indent=2))
        print(decision,flush=True)
    save(out,"AP",pd.concat(stats))
    save(out,"ladder",records)
    diagnostics=[]
    for model,z in arms.items():
        q=next(groups(z))[1]
        q=q[q.covered]
        ok,details=calibration_decision(q[["y","raw","platt"]].reset_index())
        for key,row in details.items():
            diagnostics.append(dict(model=model,N=len(q),Ibc=int(q.y.sum()),loss=key,**row,passes=ok,selected=model==champ))
        if model==champ:
            use=True if model=="original" else bool(ok)
    save(out,"calibration_gate",diagnostics)
    write(out/"retained.json",json.dumps(dict(rank=champ,base_changes=changes,selective=champ=="C",use_Platt=use,
        preserved=champ=="original",K=K,config_sha256=PIN,scope="development only",G7="NO-GO"),indent=2))
if __name__=="__main__":
    with run("ladder") as out:execute(out)
