"""Post hoc fit support and tie diagnosis. No exclusion, tuning or prediction."""
from recall_policy import guard, registered, OUT, pd, np, prop, save, run, POOL, prior_for
from protocol import calls
AUDIT="preregistration/2026-12-20_cutoff_diagnostic.md"

def describe(scope,key,z):
    a=z.final_new.to_numpy(int)
    c=calls(z.y,a)
    m=int(a.sum()); k=int(z.y.sum())
    return dict(scope=scope,band_support=key,N=len(z),Ibc=k,calls=m,TP=c["TP"],FP=c["FP"],FN=c["FN"],
        recall=prop(c["TP"],k),precision=prop(c["TP"],m),workload=prop(m,len(z)),fragile=c["fragile"])

def audit():
    guard()
    registered(AUDIT)
    dev=pd.read_csv(OUT/"recall_development.csv",float_precision="round_trip").set_index("parent")
    s=pd.read_parquet("data/processed/dev_features.parquet",columns=["g_status","r_status"])
    d=dev.join(s,validate="one_to_one")
    if d[["g_status","r_status"]].isna().any().any():raise ValueError("Fit support missing")
    d["bands"]=d[["g_status","r_status"]].eq("ok").sum(axis=1)
    p=d[d.fold.isin(POOL)]
    support=[]; ties=[]
    for scope,x in [("primary",p),("prior_available",p[p.fold.gt(2020)]),*((str(k),g) for k,g in p.groupby("fold"))]:
        for b,z in x.groupby("bands"):
            support.append(describe(scope,str(b),z))
        support.append(describe(scope,"any",x[x.bands.gt(0)]))
        if scope.isdigit():
            raw=x.final_raw.value_counts()
            for v in raw.index[raw.eq(raw.max())]:
                f=x[x.final_raw.eq(v)]
                ties.append(dict(scope=scope,raw=v,N=len(f),Ibc=int(f.y.sum()),called=int(f.final_new.sum()),
                    no_band=int(f.bands.eq(0).sum()),one_band=int(f.bands.eq(1).sum()),two_band=int(f.bands.eq(2).sum())))
    h=prior_for(p,2024).copy()
    cuts=pd.read_csv(OUT/"recall_thresholds.csv",float_precision="round_trip")
    c=cuts[cuts.arm.eq("final")&cuts.year.eq(2024)].iloc[0]
    h["block"]=np.select([h.final_raw.gt(c.raw_cut),h.final_raw.eq(c.raw_cut)],["above","equal"],default="below")
    if h.block.eq("equal").sum()!=c.ties or len(h)!=c.eligible:raise ValueError("Boundary mismatch")
    g=h.groupby(["block","bands"]).y.agg(["size","sum"]).reset_index().rename(columns={"size":"N","sum":"Ibc"})
    g["included_in_threshold_fit_calls"]=g.block.ne("below")
    g["controls"]=g.N-g.Ibc
    g["Ibc_share"]=[prop(k,n) for k,n in zip(g.Ibc,g.N)]
    save(g,"recall_boundary.csv")
    save(pd.DataFrame(support),"recall_support.csv")
    save(pd.DataFrame(ties),"recall_ties.csv")
    print(g.to_string(index=False))
    print(pd.DataFrame(support).head(8).to_string(index=False))
    print(pd.DataFrame(ties).to_string(index=False))

if __name__=="__main__":
    with run(6,"6.7c-support",AUDIT):audit()
