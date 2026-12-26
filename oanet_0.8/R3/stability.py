"""Score all five seeds identically. The R2 model stays fixed."""
from robust import *
from sklearn.metrics import average_precision_score as ap
def execute(out):
    z,d,m=inputs()
    seed_table=read(OUT/"seeds","seed_predictions").set_index("parent")
    require(seed_table.index.equals(z.index) and seed_table[str(SEED)].equals(z.raw),"Original seed mismatch")
    meta=read(OUT/"seeds","folds")
    require(meta.groupby("year").copy_hash.nunique().eq(5).all(),"Deletion masks did not change")
    rows=[];details=[]
    base=flag(m)
    for seed in D["seeds"]:
        q=m.assign(raw=seed_table.loc[m.index,str(seed)])
        take=flag(q)
        calls=q.groupby("fold").raw.rank(method="max",ascending=False)<=K
        require(calls.equals(take) and take.groupby(q.fold).sum().le(K).all(),"Budget")
        stats=metric(q.y.to_numpy(),take.to_numpy(),K*len(YEARS))
        for row in endpoints(q):
            def diff(g):return ap(g.y,g.raw)-ap(g.y,g.ref)
            observed=diff(q) if row["endpoint"]=="pooled" else (9*diff(q[~q.registry_screen])+42*diff(q[q.registry_screen]))/51
            require(np.isclose(observed,row["value"],atol=1e-11,rtol=0),"AP confirmation")
            rows.append(dict(seed=seed,**row,**{k:v for k,v in stats.items() if k not in ("N","Ibc")},
                 added=int((take&~base).sum()),lost=int((base&~take).sum()),overlap=int((base&take).sum()),
                 different_scores=int(q.raw.ne(m.raw).sum())))
        for yr,g in q.groupby("fold"):
            details.append(dict(seed=seed,year=yr,**metric(g.y.to_numpy(),take.loc[g.index].to_numpy(),K)))
    a=pd.DataFrame(rows)
    save(out,"seed_AP",a);save(out,"annual",details)
    print(a[["seed","endpoint","summary","TP","reviewed","overlap"]].to_string(index=False))
if __name__=="__main__":
    with run("stability") as out:execute(out)
