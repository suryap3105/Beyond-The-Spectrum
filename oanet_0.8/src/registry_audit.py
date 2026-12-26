"""Separate identification history from label evidence. Operates on parent-level predictions."""
from recall_policy import (AMENDMENT, OUT, guard, run, save, np, pd, json, Path, POOL, prop, fmt, parents, SEED, REP)
from metrics import newcombe, ranks
from evaluation import omission
from protocol import weights, summarize


def rate_delta(x,n,b,m):
    if min(n,m)==0:return dict(value=None,low=None,high=None,interpretation="undefined",summary="undefined")
    x,n,b,m=map(int,(x,n,b,m))
    v=x/n-b/m
    lo,hi=newcombe(x,n,b,m)
    return dict(value=v,low=lo,high=hi,interpretation="inconclusive" if lo<=0<=hi else ("higher" if lo>0 else "lower"),
        summary=fmt(v,[lo,hi]))

def census(t,receipt):
    a=t[t.fold.isin(POOL)]
    counts=[]; diff=[]
    for period,g in [("development",t),("primary",a),*((str(k),v) for k,v in t.groupby("fold"))]:
        for label,mask in [("all",g.y.ge(0)),("Ibc",g.y.eq(1)),("controls",g.y.eq(0))]:
            f=g[mask]
            m=f[f.unmatched_exact]
            n=len(m); r=int(m.registry_screen.sum())
            counts.append(dict(period=period,category=label,parents=len(f),registry_any_flag=int(f.registry_screen.sum()),
                prior_role_or_near=len(f)-n,screened=n,registry_only=r,strict=n-r,
                any_share=prop(int(f.registry_screen.sum()),len(f)),only_share=prop(r,len(f)),screened_share=prop(r,n)))
            if period not in ("development","primary"):continue
            # The creation checks in lock.py established that all registry hits were positives.
            lock_n={"all":receipt["parent_count"],"Ibc":receipt["Ibc"],"controls":receipt["parent_count"]-receipt["Ibc"]}[label]
            lock_r=0 if label=="controls" else receipt["registry_only"]
            for sample,den in (("matched",n),("full",len(f))):
                res=rate_delta(lock_r,lock_n,r,den)
                diff.append(dict(period=period,category=label,comparison=sample,locked=prop(lock_r,lock_n),dev=prop(r,den),
                     imbalance=abs(res["value"])>=.10 if den else None,**res))
    return pd.DataFrame(counts),pd.DataFrame(diff)

def label_audit(t):
    if t.parent.duplicated().any() or not t.type.isin(["SN Ib","SN Ic","SN Ic-BL","SN Ib/c"]).eq(t.y).all():
        raise ValueError("Label or identity mismatch")
    if "tns_match" in t and not t.tns_match.eq(True).all():raise ValueError("Failed archived agreement screen")
    if not (t.unmatched_exact&~t.registry_screen).eq(t.strict_exact).all():raise ValueError("Nested screens disagree")

def strata(t,scopes):
    label_audit(t)
    mix=[]; calls=[]; diff=[]
    for scope,g in scopes:
        for reg,sub in g.groupby("registry_screen"):
            tab=sub.groupby(["family","type","source"],dropna=False).size().reset_index(name="N")
            mix.append(tab.assign(scope=scope,registry=reg))
        for arm in ("final","baseline"):
            hits=[]
            for reg in (True,False):
                sub=g[g.registry_screen.eq(reg)]
                pos=sub[sub.y.eq(1)]
                n=len(pos); tp=int(pos[arm+"_call"].sum())
                hits.extend([tp,n])
                controls=len(sub)-n
                fp=int(sub.loc[sub.y.eq(0),arm+"_call"].sum())
                calls.append(dict(scope=scope,registry=reg,arm=arm,N=len(sub),Ibc=n,TP=tp,FN=n-tp,
                    controls=controls,FP=fp if controls else None,recall=prop(tp,n),FPR=prop(fp,controls),fragile=n<5 or tp<5))
            diff.append(dict(scope=scope,arm=arm,contrast="registry flag minus no flag",**rate_delta(*hits)))
    return pd.DataFrame(calls),pd.DataFrame(diff),pd.concat(mix,ignore_index=True)

def future_from_cache(z):
    """For a previously authorized cached predictions table only. This function performs no file I/O."""
    if not z.strict_exact.eq(~z.registry_screen).all():raise ValueError("Not a matched sample")
    t=z.assign(unmatched_exact=True)
    return strata(t,[("matched",t)])

def rank_summary(d,scope):
    s=d.sort_values("parent")
    y=s.y.to_numpy(int)
    f=s.final_raw.to_numpy(); b=s.baseline_raw.to_numpy()
    estimates={}
    for w in weights(len(y)):
        a=ranks(y,f,w,"AP"); v=ranks(y,b,w,"AP")
        for tag,x in [("final",a),("baseline",v),("paired",a-v)]:
            estimates.setdefault(tag,[]).append(x)
    omitted={}
    if min(y.sum(),len(y)-y.sum())>=2:
        j=omission(y,f); k=omission(y,b)
        omitted={"final":j,"baseline":k,"paired":j-k}
    result=[]
    for tag,vals in estimates.items():
        st=summarize(np.concatenate(vals))
        v=omitted.get(tag,np.array([]))
        result.append(dict(scope=scope,arm=tag,N=len(y),Ibc=int(y.sum()),prevalence=prop(int(y.sum()),len(y)),
            fragile=y.sum()<5,**st,summary=fmt(st["value"],[st["low"],st["high"]]) if st["supported"] else "undefined or insufficient",
            deletion_min=v.min() if len(v) else None,deletion_max=v.max() if len(v) else None,valid_deletions=len(v)))
    return result

def build():
    guard()
    receipt=json.loads(Path("preregistration/FINAL_LOCK.json").read_text())
    t=parents()
    counts,shares=census(t,receipt)
    save(counts,"registry_census.csv")
    save(shares,"registry_comparability.csv")
    d=pd.read_csv(OUT/"recall_development.csv",float_precision="round_trip")
    d=d[d.fold.isin(POOL)].copy()
    pd.testing.assert_frame_equal(d.set_index("parent")[list(t)].sort_index(),t[t.fold.isin(POOL)],check_dtype=False)
    d["final_call"]=d.final_new
    d["baseline_call"]=d.baseline_new
    matched=d[d.unmatched_exact]
    strict=d[d.strict_exact]
    cases=[("primary",d),("matched",matched)]
    rows,diffs,mix=strata(d,cases)
    save(rows,"registry_calls.csv"); save(diffs,"registry_recall_differences.csv"); save(mix,"registry_mix.csv")
    # Full development including training-only and diagnostic years, in addition to decision-year strata.
    z=t.groupby(["fold","family","type","source","unmatched_exact","registry_screen"]).size().reset_index(name="N")
    save(z,"registry_year_mix.csv")
    ranking=pd.DataFrame([r for name,g in [*cases,("strict",strict)] if len(g) for r in rank_summary(g,name)])
    save(ranking,"registry_AP.csv")
    print(counts[counts.period.isin(("primary","development"))].to_string(index=False))
    print(shares[shares.category.eq("Ibc")].to_string(index=False))
    print(rows.to_string(index=False))
    print(ranking[["scope","N","Ibc","arm","summary","valid","deletion_min","deletion_max"]].to_string(index=False))

if __name__=="__main__":
    with run(6,"6.7c-registry",AMENDMENT):build()
