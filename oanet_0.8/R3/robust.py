"""Paired AP and fixed-budget robustness views on cached scores."""
from work import *
from metrics import ranks,newcombe
from capacity import metric

def matrix(q,cols=("raw","ref"),seed=SEED,ws=None):
    if not len(q) or q.y.nunique()<2:return np.full((REP+1,len(cols)),np.nan)
    y=q.y.to_numpy(int)
    v=[q[key].to_numpy() for key in cols]
    if ws is None:ws=weights(len(q),seed,REP)
    return np.vstack([np.column_stack([ranks(y,s,w,"AP") for s in v]) for w in ws])
def strat(q,cols=("raw","ref")):
    return sum(n/51*matrix(q[q.registry_screen.eq(flag)],cols,SEED+1+int(flag)) for flag,n in ((False,9),(True,42)))
def point(q,key):
    if not len(q) or q.y.nunique()<2:return np.nan
    return ranks(q.y.to_numpy(int),q[key].to_numpy(),np.ones((1,len(q)),int),"AP")[0]
def contrast(q,z):
    a,b=z.T
    c=summary(a-b)
    return dict(N=len(q),Ibc=int(q.y.sum()),ap=summary(a)["summary"],reference=summary(b)["summary"],**c)
def endpoints(q,cols=("raw","ref")):
    return [dict(endpoint=key,**contrast(q,fn(q,cols))) for key,fn in [("primary",strat),("pooled",matrix)]]
def removal_scores(q):
    def delete(g):
        n=len(g)
        w=np.ones((n+1,n),int);np.fill_diagonal(w[1:],0)
        arr=matrix(g,ws=[w])
        delta=arr[:,0]-arr[:,1]
        return delta[0],pd.Series(delta[1:],index=g.index)
    p,d=delete(q)
    ret=pd.DataFrame(dict(pooled_after=d,pooled_change=d-p))
    s=0.;change=pd.Series(0.,index=q.index)
    for flag,num in [(False,9),(True,42)]:
        a,g=delete(q[q.registry_screen.eq(flag)])
        s+=a*num/51
        change.loc[g.index]=(g-a)*num/51
    ret["primary_change"]=change;ret["primary_after"]=s+change
    ret["abs_change"]=change.abs()
    ret=ret.join(q[["oid","y","registry_screen","bands","fold"]])
    return ret.sort_values("abs_change",ascending=False,kind="stable")
def influence(q,out):
    d=removal_scores(q)
    save(out,"influence",d.reset_index())
    cases=[("intact",[]),("top1",list(d.index[:1])),("top5",list(d.index[:5])),
           ("pooled_top1",[d.pooled_change.abs().idxmax()])]
    rows=[]
    for case,removed in cases:
        g=q.drop(index=removed)
        r=endpoints(g)
        for e in r:rows.append(dict(scenario=case,removed=" ".join(removed),passes=all(x["direction"]=="higher" for x in r),**e))
    save(out,"deletions",rows)
def yviews(z,dev,m,out):
    rows=[]
    for pop,q in [("matched",m),("full",dev),("diagnostic",z[z.fold.eq(2019)])]:
        items=[("separate_2019",q)] if pop=="diagnostic" else [("all",q)]+[(how+str(yr),q[q.fold.eq(yr) if how=="only_" else q.fold.ne(yr)]) for yr in YEARS for how in ("only_","omit_")]
        for scenario,g in items:
            vals=endpoints(g) if pop=="matched" else [dict(endpoint="pooled",**contrast(g,matrix(g)))]
            for e in vals:rows.append(dict(population=pop,scenario=scenario,**e))
    save(out,"years",rows)
def sensitivity(dev,m,out):
    ap=[]; costs=[]; gaps=[]
    for pop,q in [("matched",m),("full",dev)]:
        calls={k:flag(q,k) for k in ("raw","ref")}
        sets=[("all","all",q),("strict","strict_exact",q[q.strict_exact]),
              ("control_sensitivity","unflagged positives, all controls",q[~q.registry_screen|q.y.eq(0)])]
        for axis in ["registry_screen","source","bands","family"]:
            sets.extend((axis,str(key),g) for key,g in q.groupby(axis))
        sets.extend([("fits","failed",q[q.bands.lt(2)]),("fits","fitted",q[q.bands.eq(2)])])
        sets.extend(("subtype",key,g) for key,g in q[q.y.eq(1)].groupby("type"))
        for axis,name,g in sets:
            info=dict(population=pop,axis=axis,group=name)
            target=pd.concat([g,q[q.y.eq(0)]]).sort_index() if axis=="subtype" else g
            ap.append(dict(**info,prevalence=rate(target.y.sum(),len(target)),**contrast(target,matrix(target))))
            for key,take in calls.items():
                chosen=take.loc[g.index]
                stats=metric(g.y.to_numpy(),chosen.to_numpy())
                if g.y.nunique()<2:
                    stats["precision_pct"]=stats["Ibc_per_100_reviewed"]="undefined"
                costs.append(dict(**info,model=key,**stats))
        for key,take in calls.items():
            y=q[q.y.eq(1)]
            a=y[y.registry_screen];b=y[~y.registry_screen]
            i,j=int(take.loc[a.index].sum()),int(take.loc[b.index].sum())
            lo,hi=newcombe(i,len(a),j,len(b))
            gaps.append(dict(population=pop,model=key,flagged=rate(i,len(a)),unflagged=rate(j,len(b)),
                difference=ci(i/len(a)-j/len(b),lo,hi)))
    save(out,"sensitivity_ap",ap);save(out,"sensitivity_K",costs);save(out,"registry_gap",gaps)
def label_lists(m,out):
    sel=flag(m)
    require(m.index.is_unique and m.oid.is_unique,"Identities")
    allrows=m.assign(selected=sel,missing_time=m.classification_utc.isna(),parent_name=m.index)
    positive=allrows[allrows.y.eq(1)].sort_values(["spectrum_link","missing_time","bands","epochs","parent_name"],
        ascending=[True,False,True,True,True]).head(D["case_limit"])
    neg=allrows[allrows.y.eq(0)].sort_values(["raw","parent_name"],ascending=[False,True])
    for label,table in [("Ibc_priority",positive),("actual_false_calls",neg[neg.selected].head(D["case_limit"])),
                         ("high_scoring_controls",neg.head(D["case_limit"]))]:
        rows=[]
        for i,(parent,x) in enumerate(table.iterrows(),1):
            reason=["Inventory link present" if x.spectrum_link else "No inventory link",
                    "classification time unknown" if x.missing_time else "time present",str(x.bands)+" successful bands",
                    str(x.epochs)+" total band epochs"]
            rows.append(dict(priority=i,parent=parent,oid=x.oid,type=x.type,season=x.fold,source=x.source,
                selected=bool(x.selected),status="Ibc label check" if x.y else "false call" if x.selected else "unselected control",
                score=x.raw,platt=x.platt,reason=", ".join(reason),registry=x.registry_screen,
                TNS="https://www.wis-tns.org/object/"+parent,broker=("https://fink-portal.org/" if x.source=="Fink" else "https://alerce.online/object/")+x.oid,
                reviewer_status="Pending manual verification"))
        save(out,label,rows)
def calcheck(m,out):
    from g4_amendment import calibration_losses
    data=[]
    for tag,q in [("failed",m[m.bands.lt(2)]),("fitted",m[m.bands.eq(2)])]:
        y=q.y.to_numpy()
        vals=[]
        for w in weights(len(q),SEED,REP):
            v=[calibration_losses(y,q[k].to_numpy(),w) for k in ("raw","platt")]
            vals.append(np.column_stack([a["Brier"] for a in v]+[a["ECE"] for a in v]))
        br,bp,er,ep=np.vstack(vals).T
        for lab,raw,p in [("Brier",br,bp),("ECE",er,ep)]:
            data.append(dict(group=tag,N=len(q),Ibc=int(q.y.sum()),metric=lab,raw=summary(raw)["summary"],
               platt=summary(p)["summary"],**summary(p-raw)))
    save(out,"calibration",data)
    for name in ["reliability","distributions"]:
        a=read(ROOT/"R2/evidence/diagnostics",name)
        save(out,name,a.query("model=='B' and population=='matched' and fold=='pooled' and group in ['failed','fitted']"))
def execute(out):
    z,dev,m=inputs()
    yviews(z,dev,m,out)
    influence(m,out)
    sensitivity(dev,m,out)
    label_lists(m,out)
    calcheck(m,out)
    print(read(out,"deletions").to_string(index=False))
if __name__=="__main__":
    with run("sensitivity") as out:execute(out)
