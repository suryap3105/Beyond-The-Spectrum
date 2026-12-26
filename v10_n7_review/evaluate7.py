"""Evaluation only. Never choose a rule by looking at a named event or a later panel."""
from common7 import *
from temporal7 import ranking
def select(a,y,cuts,b,rule):
    if rule=="rank":
        return np.column_stack([ranked(v,y,b) for v in a.T])
    return a>np.array([cuts[m][b] for m in "ABCD"])
def bootstrap(a,y,cuts):
    # Unique supernovae, class-stratified paired resampling. No repeated fits as units.
    rng=np.random.default_rng(707010)
    pos,neg=a[y],a[~y]
    n,m=len(pos),len(neg)
    res={}
    for _ in range(20):
        vp=pos[rng.integers(n,size=(100,n))]
        vn=neg[rng.integers(m,size=(100,m))]
        limits=np.sort(vn,axis=1)[:,::-1]
        for rule in ["rank","fixed"]:
            def flags(b):
                c=limits[:,[num(m,b)],:] if rule=="rank" else np.array([cuts[j][b] for j in "ABCD"])
                return vp>c,vn>c
            bindp,bindn=flags("binding")
            for budget in CAP:
                hit,false=flags(budget)
                hp,hn=(bindp[:,:,[0]],bindn[:,:,[0]]) if budget=="strict" else (hit[:,:,[0]],false[:,:,[0]])
                for mode in ["standalone","protected"]:
                    p,f=(hit,false) if mode=="standalone" else (hit|hp,false|hn)
                    tp,fp=p.sum(1),f.sum(1)
                    refs={"H_same":(hit[:,:,[0]],false[:,:,[0]]),"B_same":(hit[:,:,[1]],false[:,:,[1]])}
                    if budget=="strict":
                        refs.update(H_binding=(hp,hn),B_binding=(bindp[:,:,[1]],bindn[:,:,[1]]))
                    for label,(rp,rn) in refs.items():
                        diff=tp-rp.sum(1)
                        df=fp-rn.sum(1)
                        lost=(rp&~p).sum(1)
                        res.setdefault((budget,rule,mode,label),[]).append(np.stack([diff,df,lost,fp],axis=2))
    rows=[]
    for key,blocks in res.items():
        r=np.concatenate(blocks)
        for j,arm in enumerate("ABCD"):
            g,f,l,total=r[:,j].T
            rows.append(dict(budget=key[0],rule=key[1],policy=key[2],reference=key[3],model=arm,draws=len(g),
                deltaTP_low=np.quantile(g,.025),deltaTP_high=np.quantile(g,.975),
                deltaFP_low=np.quantile(f,.025),deltaFP_high=np.quantile(f,.975),
                fraction_gain_retained_under_cap=np.mean((g>0)&(l==0)&(total<=num(m,key[0])))))
    return rows
def run():
    check(O/"prediction_lock.json")
    p,neg,panels=populations()
    cuts=json.loads((O/"cuts.json").read_text())
    z=read(O/"scores.csv")
    one=read(O/"single_rotation.csv")
    rows=[];details=[];metrics=[];intervals=[];cost=[]
    for panel,q in panels.items():
        y=q.truth.eq("Ibc").values
        ordinary=q.branch.isin(["Ib","Ic"]).values
        for how,s in [("primary",z),("one_rotation",one)]:
            if panel=="development" and how!="primary":continue
            a=s.loc[q.index].values
            tag=dict(panel=panel,aggregation=how)
            for arm,v in zip("ABCD",a.T):
                metrics.append(dict(**tag,model=arm,**ranking(q,v)))
            if how=="primary" and panel in ["development","chronological"]:
                intervals.extend([dict(panel=panel,**d) for d in bootstrap(a,y,cuts)])
            for rule in ("rank","fixed"):
                binding=select(a,y,cuts,"binding",rule)
                anchor=binding[:,0]
                h12,original=select(a,y,cuts,"binding","rank")[:,:2].T
                for b in CAP:
                    calls=select(a,y,cuts,b,rule)
                    ref=anchor if b=="strict" else calls[:,0]
                    for j,key in enumerate("ABCD"):
                        raw=calls[:,j]
                        for mode,d in [("standalone",raw),("protected",raw|ref)]:
                            result=summary(y,d,ref)
                            same=calls[:,0]
                            b_same=calls[:,1]
                            assert mode!="protected" or (result["lost"]==result["fp_removed"]==0)
                            rows.append(dict(**tag,budget=b,rule=rule,policy=mode,model=key,**result,
                                allowed=num(sum(~y),b),within_budget=result["FP"]<=num(sum(~y),b),
                                reference_H_budget="binding" if b=="strict" else b,
                                lost_vs_binding_H=sum(~d&y&anchor),lost_vs_H_rank_binding=sum(~d&y&h12),
                                lost_vs_B_rank_binding=sum(~d&y&original),lost_vs_H_same=sum(~d&y&same),
                                lost_vs_B_same=sum(~d&y&b_same),gain_vs_B_same=sum(d&y&~b_same),
                                FP_added_vs_B_same=sum(d&~y&~b_same),FP_removed_vs_B_same=sum(~d&~y&b_same),
                                ordinary_TP=sum(ordinary&d),ordinary_n=sum(ordinary)))
                            if how=="primary":
                                for i in np.flatnonzero(d!=ref):
                                    details.append(dict(panel=panel,model=key,budget=b,rule=rule,policy=mode,
                                        oid=q.index[i],parent=q.parent.iloc[i],truth=q.truth.iloc[i],branch=q.branch.iloc[i],
                                        action="added" if d[i] else "lost"))
            if panel=="development":
                native=read(V/"H_oof.csv").loc[q.index,"native"].to_numpy()
                target=select(a,y,cuts,"binding","rank")[:,1]&y
                for key,v in zip("ABCD",a.T):
                    for set_name,required in [("B15",target),("H12",select(a,y,cuts,"binding","rank")[:,0]&y)]:
                        cutoff=v[required].min()
                        cost.append(dict(model=key,retain=set_name,floor=cutoff,minimum_FP=sum((v>=cutoff)&~y),
                                         TP=sum((v>=cutoff)&y)))
                    extra=v>z.loc[neg,key].max() if key!="A" else np.zeros_like(native)
                    rows.append(dict(**tag,budget="native",rule="max_negative",policy="protected",model=key,
                                     **summary(y,native|extra,native),allowed=sum(native&~y),
                                     within_budget=not np.any(extra & ~native & ~y)))
    scores=pd.DataFrame(rows)
    ci=pd.DataFrame(intervals)
    save(scores,"comparison.csv");save(details,"changes.csv");save(metrics,"ranking_metrics.csv")
    save(ci,"paired_intervals.csv");save(cost,"retention_cost.csv")
    # No silent exclusion of unofficial or censored later outcomes.
    later=read(T/"outcomes.csv")
    unresolved=later[~later.truth.isin(["Ia","II","Ibc"])]
    save(unresolved[["parent","truth","full90"]].join(z).reset_index(),"unscored_later.csv")
    main=scores.query("aggregation=='primary' and policy=='standalone' and budget!='native'")
    print(main.query("panel=='development'")[["model","budget","rule","TP","FP","lost","lost_vs_B_rank_binding","precision083"]].round(3).to_string(index=False))
    seal("evaluation_lock",[O/"prediction_lock.json",O/"comparison.csv",O/"paired_intervals.csv",O/"ranking_metrics.csv",
           O/"changes.csv",O/"retention_cost.csv",O/"unscored_later.csv"])
if __name__=="__main__":run()
