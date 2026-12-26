"""Development-only feature, exact tie and fit-failure diagnostics."""
from core import *
def vector_audit(t,x,cfg,out):
    audits=[]
    for name in ("final","baseline"):
        spec=cfg[name]
        model=next(iter(spec["artifacts"]))
        require(sha(model)==spec["artifacts"][model],"Serialized model mismatch")
        text=Path(model).read_text()
        names=spec["features"]
        require("feature_names="+" ".join(names)+"\n" in text and "[use_missing: 1]" in text and "[zero_as_missing: 0]" in text,"Feature contract")
        audits.append(dict(arm=name,file=model,use_missing=True,zero_as_missing=False,fields=len(names),feature_names=" ".join(names)))
    save(out,"model_contract",audits)
    rows=[]
    for b in "gr":
        bad=t[b+"_status"].ne("ok")
        require(x[b+"_success"].eq((~bad).astype(int)).all(),"Fit flag")
        for col in names:
            if col.startswith(b+"_") and not col.endswith("_success") and not col.startswith("g_minus_r"):
                require(x.loc[bad,col].isna().all(),col)
    require(x.loc[t.bands.lt(2),["g_minus_r_0","g_minus_r_10","g_minus_r_30"]].isna().all().all(),"Color leak")
    require(len(x.loc[t.bands.eq(0),names].drop_duplicates())==1,"Distinct no-fit predictors")
    for label,sub in t.groupby("support"):
        for col in names:
            a=x.loc[sub.index,col]
            rows.append(dict(support=label,N=len(sub),Ibc=int(sub.y.sum()),feature=col,missing=int(a.isna().sum()),
                missing_share=rate(a.isna().sum(),len(a)),zero=int(a.eq(0).sum()),unique_nonmissing=a.nunique()))
    save(out,"feature_audit",rows)
    reasons=[]; bands=[]
    for yy,z in [*((str(i),s) for i,s in t.groupby("fold")),*list(views(t))[:2]]:
        for label,q in [("all",z),*z.groupby("family")]:
            row=dict(scope=yy,family=label,N=len(q),Ibc=int(q.y.sum()))
            for i,status in enumerate(C["groups"]):
                k=int(q.bands.eq(i).sum())
                row[status]=k;row[status+"_rate"]=rate(k,len(q))
            bands.append(row)
            for b in "gr":
                v=q[b+"_status"]
                k=int(v.ne("ok").sum())
                cause={reason:int(v.eq(reason).sum()) for reason in ("few_epochs","nonconvergence","nonphysical")}
                require(sum(cause.values())==k,"Unknown failure")
                reasons.append(dict(scope=yy,family=label,N=len(q),Ibc=int(q.y.sum()),band=b,failed=k,
                   failed_Ibc=int(q.loc[v.ne("ok"),"y"].sum()),failure_rate=rate(k,len(q)),**cause,
                   **{key+"_rate":rate(value,len(q)) for key,value in cause.items()}))
    save(out,"fit_support",bands)
    save(out,"fit_failures",reasons)

def tie_census(t,out):
    summary=[];blocks=[];members=[];hist=[]
    for scope,g in views(t):
        if g.empty:continue
        for col in ("final_raw","final_prob","baseline_raw"):
            require(np.isfinite(g[col]).all(),"Missing scores")
            for status,z in [("all",g),*g.groupby("support")]:
                sizes=z.groupby(col,sort=False).size()
                tied=sizes[sizes.ge(C["tie_min"])]
                mass=int(tied.sum())
                pos=int(z.loc[z[col].isin(tied.index),"y"].sum())
                summary.append(dict(scope=scope,score=col,support=status,N=len(z),Ibc=int(z.y.sum()),distinct=len(sizes),
                    singletons=int(sizes.eq(1).sum()),blocks=len(tied),mass=mass,tied_Ibc=pos,
                    mass_share=rate(mass,len(z)),largest=int(tied.max()) if len(tied) else 0))
                for size,k in tied.value_counts().sort_index().items():
                    hist.append(dict(scope=scope,score=col,support=status,N=len(z),Ibc=int(z.y.sum()),size=size,
                         blocks=k,mass=size*k,mass_share=rate(size*k,len(z))))
                for value,a in z[z[col].isin(tied.index)].groupby(col,sort=False):
                    block=len(blocks)+1
                    counts={s:int(a.support.eq(s).sum()) for s in C["groups"]}
                    blocks.append(dict(block=block,scope=scope,score=col,support=status,value=value,
                       N=len(z),Ibc=int(z.y.sum()),size=len(a),positives=int(a.y.sum()),mass_share=rate(len(a),len(z)),
                       composition=rate(a.y.sum(),len(a)),mixed=a.support.nunique()>1,**counts))
                    members.extend(dict(block=block,parent=r.Index,fold=r.fold,support=r.support,y=r.y) for r in a.itertuples())
                require(len(z)==mass+sizes.eq(1).sum(),"Tie census")
    save(out,"tie_summary",summary);save(out,"tie_histogram",hist)
    save(out,"tie_blocks",blocks);save(out,"tie_members",members)

def boundary(t,x,cfg,out):
    from scipy.special import expit,logit
    q=t[t.fold.eq(2023)&t["last"].lt(before(2024))].copy()
    spec=cfg["final"]
    cuts=pd.read_csv(I["thresholds"],float_precision="round_trip")
    r=cuts[cuts.arm.eq("final")&cuts.year.eq(2024)].iloc[0]
    require(len(q)==spec["prior_N"] and int(q.y.sum())==r.Ibc,"Prior pool")
    z=q.final_raw
    c=z[q.y.eq(1)].nlargest((int(q.y.sum())+1)//2).min()
    a,b=spec["calibration"]
    p=expit(a*logit(np.clip(z,.0001,.9999))+b)
    require(c==r.raw_cut and (p>=spec["cutoff"]).eq(z.ge(c)).all(),"Mapping")
    require((p==spec["cutoff"]).eq(z.eq(c)).all(),"Mapped tie split")
    q["relation"]=np.select([z.gt(c),z.eq(c)],["above","equal"],default="below")
    q["mapped_by_proposed_map"]=p
    save(out,"prior_members",q.reset_index()[["parent","oid","support","g_status","r_status","y","relation","final_raw","mapped_by_proposed_map"]])
    rows=[]
    for label,w in q.groupby("relation"):
        rows.append(dict(relation=label,N=len(q),Ibc=int(q.y.sum()),size=len(w),positives=int(w.y.sum()),
            share=rate(len(w),len(q)),Ibc_share=rate(w.y.sum(),len(w)),distinct_vectors=len(x.loc[w.index,spec["features"]].drop_duplicates()),
            neither=int(w.bands.eq(0).sum()),few_both=int((w.g_status.eq("few_epochs")&w.r_status.eq("few_epochs")).sum()),
            raw_boundary=c,probability_boundary=spec["cutoff"]))
    save(out,"prior_boundary",rows)
    require(q.relation.eq("equal").sum()==r.ties,"Archived mass")
