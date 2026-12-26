"""Eligibility and registry history. No final-window group breakdown is used."""
from core import *
def controls(t,out):
    t=t.copy()
    require((~(t.identity_registry|t.v07_registry)|t.registry_screen).all(),"Registry union mismatch")
    t["screen_step"]=np.select([t.model_screen&t.near_record,t.model_screen,t.near_record],
        ["both","role_only","proximity_only"],default="matched")
    t["flag_source"]=np.select([t.identity_registry&t.v07_registry,t.identity_registry,t.v07_registry,t.registry_screen],
        ["backfill+recruitment","backfill","recruitment","other_only"],default="none")
    # Retained named indicators may overlap other components of the union.
    save(out,"control_flags",t[t.y.eq(0)].reset_index()[["parent","oid","fold","family","source","screen_step",
        "identity_registry","v07_registry","flag_source","registry_screen","unmatched_exact","strict_exact"]])
    dev=t[t.fold.isin(C["years"])]
    periods=[("primary_2020_23",dev),("early",dev[dev.fold.le(2021)]),("recent",dev[dev.fold.ge(2022)]),
           *((str(k),g) for k,g in t.groupby("fold"))]
    records=[];history=[]
    for label,d in periods:
        for family in ["controls","Ia","II","Ibc"]:
            z=d[d.y.eq(0)] if family=="controls" else d[d.family.eq(family)]
            for reason in ("both","role_only","proximity_only","matched"):
                a=z[z.screen_step.eq(reason)]
                history.append(dict(scope=label,family=family,N=len(z),Ibc=int(z.y.sum()),reason=reason,parents=len(a),
                   share=rate(len(a),len(z)),exposed=int(a.registry_screen.sum()),exposure=rate(a.registry_screen.sum(),len(a))))
            for src,q in [("all",z),*z.groupby("source")]:
                for rule,g in [("exact",q),("matched",q[q.unmatched_exact])]:
                    x=int(g.registry_screen.sum())
                    tabs={k:int(g.flag_source.eq(k).sum()) for k in ("backfill+recruitment","backfill","recruitment","other_only")}
                    require(sum(tabs.values())==x,"Registry count")
                    records.append(dict(scope=label,family=family,broker=src,rule=rule,N=len(g),Ibc=int(g.y.sum()),
                        exposed=x,exposure=rate(x,len(g)),**tabs))
    save(out,"registry_by_year",records)
    save(out,"screen_exclusions",history)
    df=pd.DataFrame(records)
    selected=df[df.rule.eq("matched")&df.family.eq("controls")&df.broker.eq("all")].set_index("scope")
    early=selected.loc["early"]; recent=selected.loc["recent"]
    a,n,b,m=map(int,[recent.exposed,recent.N,early.exposed,early.N])
    if min(n,m):
        lo,hi=newcombe(a,n,b,m)
        diff=ci(a/n-b/m,lo,hi)
        verdict="inconclusive" if lo<=0<=hi else ("higher" if lo>0 else "lower")
    else:diff=verdict="undefined"
    save(out,"control_time",[dict(N=n+m,Ibc=0,early=early.exposure,recent=recent.exposure,recent_minus_early=diff,interpretation=verdict)])
