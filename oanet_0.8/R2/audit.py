"""Independent checks for the archived decision using sklearn AP on direct repeated indices."""
from diagnostics import load_arms,MODELS
from experiment import *
from sklearn.metrics import average_precision_score,brier_score_loss
from statsmodels.stats.proportion import proportion_confint
from scipy.special import expit,logit

def execute(out):
    records=[]
    def ok(test,valid):
        require(bool(valid),test)
        records.append(dict(check=test,passed=True))
    def close(test,a,b):
        ok(test,np.allclose(a,b,atol=1e-11,rtol=0,equal_nan=True))
    ladder=OUT/"ladder"; diag=OUT/"diagnostics"
    scores=load_arms(ladder)
    decisions=read(diag,"decisions")
    budget=read(diag,"budget")
    hist=read(diag,"reliability")
    loss=read(diag,"calibration")
    table=read(ladder,"AP").query("population=='matched' and fold=='pooled'")
    chosen=json.loads((ladder/"retained.json").read_text())
    t,dev,m=development()
    z=scores["original"]
    ok("All archived raw and mapped scores",z.raw.equals(t.loc[z.index,"final_raw"]) and z.platt.equals(t.loc[z.index,"final_prob"]))
    ok("Never rank 2019 for review",not decisions.fold.eq(2019).any())
    ok("Original features relayed into B without extra shapes",set(json.loads((ladder/"features_B.json").read_text()))==
       set(ml.fields(False)+additions("B")+ (additions("A") if "A" in chosen["base_changes"] else [])))
    # Independent calculation from original, unaugmented observations.
    b=read(ladder,"basic").set_index("parent")
    obs=pd.read_parquet("data/processed/development.parquet",columns=["parent","band","magpsf","mjd","trigger"])
    trigger=obs.groupby("parent").trigger.first().reindex(b.index)
    for no,band in enumerate("gr"):
        q=obs[obs.band.eq(no)]
        c=q.groupby(["parent","mjd"],as_index=False).magpsf.median()
        peak=c.sort_values(["parent","magpsf","mjd"]).drop_duplicates("parent").set_index("parent").loc[b.index]
        distinct=c.groupby("parent").mjd.agg(["size","max","min"]).loc[b.index]
        expected=pd.concat([q.groupby("parent").size().loc[b.index],distinct["size"],distinct["max"]-distinct["min"],
                            peak.magpsf,peak.mjd-trigger],axis=1)
        close(band+" basic features",b[[band+"_"+v for v in D["B_per_band"]]],expected)
    for arm,s in scores.items():
        ok(arm+" parent coverage",s.index.equals(z.index) and s.y.equals(z.y) and s["fold"].equals(z["fold"]))
        ok(arm+" abstention",s.covered.equals(s.raw.notna()) and s.covered.equals(s.platt.notna()) and
           (s.covered.equals(s.bands.eq(2)) if arm=="C" else s.covered.all()))
        cal=read(ladder,"calibration_"+arm)
        for row in cal.itertuples():
            valid=s[s.fold.eq(row.fold)&s.covered]
            history=s[s.fold.ge(2020)&s.fold.lt(row.fold)&s.covered & t.loc[s.index,"last"].lt(before(row.fold))]
            last=history[history.fold.eq(history.fold.max())]
            ok(f"{arm} {row.fold} Platt dates",len(last)==row.prior_n and int(last.y.sum())==row.prior_Ibc and
                (not len(last) or (row.prior_year==last.fold.max() and row.latest_mjd<row.boundary)))
            pred=valid.raw if row.identity else expit(row.slope*logit(valid.raw.clip(.0001,.9999))+row.intercept)
            close(f"{arm} {row.fold} Platt transform",valid.platt,pred)
        for pop,ids in [("full",dev.index),("matched",m.index)]:
            q=s.loc[ids]
            r=decisions[decisions.model.eq(arm)&decisions.population.eq(pop)].set_index("parent").loc[ids]
            actual=q.groupby("fold").raw.rank(method="max",ascending=False).le(K)
            ok(arm+" "+pop+" whole ties",actual.equals(r.call))
            ok(arm+" "+pop+" cap and queue",(r.call|r.offered).groupby(q.fold).sum().le(K).all()
                and r.referral.equals(~q.covered) and not (r.call&r.referral).any())
            for grp,x in [("all",q),("covered",q[q.covered]),("failed",q[q.bands.lt(2)]),("fitted",q[q.bands.eq(2)])]:
                a=budget.query("model==@arm and population==@pop and fold=='pooled' and group==@grp").iloc[0]
                flag=actual.loc[x.index]
                ok(arm+" "+pop+" "+grp+" counts",int(x.y[flag].sum())==a.TP and flag.sum()==a.reviewed and
                   a.FN+a.TP==x.y.sum() and a.FP+a.TP==a.reviewed and a.referrals==(~x.covered).sum())
    for r in loss.itertuples():
        s=scores[r.model]
        g=s[s.fold.ge(2020)] if r.fold=="pooled" else s[s.fold.eq(int(r.fold))]
        if r.population=="matched":g=g[g.unmatched_exact]
        g=g[{"all":g.bands.ge(0),"failed":g.bands.lt(2),"fitted":g.bands.eq(2),"neither":g.bands.eq(0),"one":g.bands.eq(1)}[r.group]]
        g=g[g.covered]
        h=hist[(hist.model==r.model)&(hist.population==r.population)&(hist.fold==r.fold)&(hist.group==r.group)&(hist.output==r.output)]
        title=" ".join([r.model,r.population,r.fold,r.group,r.output])
        ok(title+" scored counts",len(g)==r.scored==h.n.sum() and h.positive.sum()==g.y.sum() and len(h)==10)
        if not len(g):
            ok(title+" no invented loss",pd.isna(r.brier) and pd.isna(r.ece))
            continue
        v=g[r.output].to_numpy()
        labels=g.y.to_numpy()
        ix=np.searchsorted(np.arange(1,10)/10,v,side="right")
        close(title+" bin counts",np.bincount(ix,minlength=10),h.n)
        close(title+" bin positives",np.bincount(ix,weights=labels,minlength=10),h.positive)
        ece=np.abs(np.bincount(ix,weights=v-labels,minlength=10)).sum()/len(g)
        close(title+" losses",[brier_score_loss(labels,v),ece],[r.brier,r.ece])
    nonempty=hist[hist.n.gt(0)]
    low,high=proportion_confint(nonempty.positive.to_numpy(),nonempty.n.to_numpy(),method="wilson")
    close("Reliability Wilson intervals",np.c_[low,high],nonempty[["low","high"]].to_numpy())

    # No weighted AP routine here. Repeat parent indices explicitly in sklearn.
    boot={}
    for tag,q,seed in [("pooled",m,SEED),("unflagged",m[~m.registry_screen],SEED+1),("flagged",m[m.registry_screen],SEED+2)]:
        y=q.y.to_numpy()
        indices=np.vstack([np.arange(len(q)),np.random.default_rng(seed).integers(len(q),size=(REP,len(q)))])
        block={}
        for name,arm in scores.items():
            v=arm.loc[q.index,"raw"].fillna(-2.).to_numpy()
            block[name]=np.array([average_precision_score(y[idx],v[idx]) if np.ptp(y[idx]) else np.nan for idx in indices])
        boot[tag]=block
        print("Verified direct samples",tag,flush=True)
    boot["primary"]={model:(9*boot["unflagged"][model]+42*boot["flagged"][model])/51 for model in MODELS}
    champ="original"
    for r in read(ladder,"ladder").itertuples():
        ok(r.model+" order",r.reference==champ and D["order"][r.Index]==r.model)
        keep=True
        for tag,block in boot.items():
            diff=block[r.model]-block[champ]
            bounds=np.nanpercentile(diff[1:],[.5,2.5,97.5,99.5])
            v=table[(table.model==r.model)&(table.analysis==tag)&table.metric.eq("difference")].iloc[0]
            close(r.model+" "+tag+" sklearn point, 95% and 99%",np.r_[diff[0],bounds],[v.value,v.low99,v.low,v.high,v.high99])
            if tag in ("primary","pooled"):keep=keep and bounds[1]>0 and np.isfinite(diff[1:]).sum()>=1000
        ok(r.model+" decision",bool(keep)==r.keep)
        if keep:champ=r.model
    ok("Retained ranking",champ==chosen["rank"])
    ok("C rank unchanged on covered objects",scores["C"].raw.equals(scores[r.reference].raw.where(scores["C"].covered)))
    ok("No filled missing observations",all(np.isnan(basic(np.empty((0,5)))[k]) for k in additions("B") if not k.endswith(("epochs","detections"))))
    toy=np.array([[0,0,0,1,21],[0,0,0,1,19],[1,0,0,1,20],[3,1,0,1,19]],float)
    a=basic(toy)
    ok("Median, earliest tie and single epoch",a["g_brightest_mag"]==20 and a["g_brightest_day"]==0 and
       a["g_detections"]==3 and a["g_epochs"]==2 and np.isnan(a["r_brightest_mag"]))
    save(out,"checks",records)
    print(len(records),"checks passed",flush=True)
if __name__=="__main__":
    with run("audit") as out:execute(out)
