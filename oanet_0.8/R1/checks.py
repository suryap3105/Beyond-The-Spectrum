"""Cross-check R1 on development inputs. No test inference, no model selection."""
from base import *
from capacity import selection
from feasibility import band
from power import library,grid,population,draws,prep,at
from sklearn.metrics import average_precision_score as ap,precision_recall_curve
from statsmodels.stats.proportion import proportion_confint
from scipy.special import logit
from scipy.optimize import brentq
from scipy.stats import norm

def execute(out):
    t,d,m=development()
    checks=[]
    def ok(name,v):
        require(bool(v),name)
        checks.append({"check":name,"passed":True})
    def near(name,u,v):ok(name,np.allclose(u,v,rtol=0,atol=1e-11,equal_nan=True))
    cap=OUT/"capacity"
    a=read(cap,"budget");e=read(cap,"boundary");r=read(cap,"pr_curves")
    z=read(cap,"seasonal_path"); j=read(cap,"decisions")
    for pop,g in scopes(d,m):
        for arm in C["arms"]:
            for season,s in [("pooled",g),*((str(yy),q) for yy,q in g.groupby("fold"))]:
                pr,rec,cut=precision_recall_curve(s.y,s[arm])
                pred=r[r.population.eq(pop)&r.arm.eq(arm)&r.fold.eq(season)]
                near(f"{pop} {arm} {season} sklearn curve",pred[["precision","recall","cutoff"]].to_numpy(),np.c_[pr[:-1],rec[:-1],cut][::-1])
            for k in C["caps"]:
                chosen=j[j.population.eq(pop)&j.arm.eq(arm)&j.K.eq(k)].set_index("parent").reviewed.reindex(g.index)
                # The maximal rank of a score is the last place occupied by its entire tie.
                target=g.groupby("fold")[arm].rank(ascending=False,method="max").le(k)
                ok(f"{pop} {arm} K{k} rank equivalence",target.eq(chosen).all())
                s=a[a.population.eq(pop)&a.arm.eq(arm)&a.K.eq(k)&a.fold.eq("pooled")&a.status.eq("all")].iloc[0]
                path=z[z.population.eq(pop)&z.arm.eq(arm)&z.K.eq(k)].iloc[0]
                ok(f"{pop} {arm} K{k} workload",chosen.sum()==s.reviewed==path.reviewed and int(g.y[chosen].sum())==s.TP==path.TP)
                for yr,p in g.groupby("fold"):
                    block=e[e.population.eq(pop)&e.fold.eq(yr)&e.arm.eq(arm)&e.K.eq(k)&e.edge.eq("nominal")]
                    all_row=block[block.subgroup.eq("all")].iloc[0]
                    actual=p[arm].eq(p[arm].nlargest(k).min())
                    ok(f"{pop} {yr} {arm} K{k} tie partition",all_row.block_size==int(actual.sum())==
                       block[block.subgroup.isin(["failed","fitted"])].within_group.sum())
    ok("No budget on diagnostic 2019",not j.fold.eq(2019).any())
    large=read(cap,"block177").iloc[0]
    q=d[d.fold.eq(large.fold)]
    for k in [int(large.rank_first)-1,int(large.rank_first),int(large.rank_last)-1,int(large.rank_last)]:
        take,_=selection(q,"final_raw",k)
        ok(f"177-block rule rank {k}",int(take[q.final_raw.eq(large.score)].sum())==(177 if k>=large.rank_last else 0))
    mock=pd.DataFrame(dict(v=[.9,.9,.9,.7,.6]))
    ok("No split when first tie exceeds K",not selection(mock,"v",2)[0].any())
    ok("Exact block end accepted",selection(mock,"v",3)[0].sum()==3)
    ok("Band support toy case",band(np.arange(5),np.array([22,21,19,20,21]))[0]["shape"])
    ok("Missing decline rejected",not band(np.arange(5),np.array([22,21,20,19,20]))[0]["shape"])
    features=read(OUT/"feasibility","support_by_parent").set_index("parent")
    ok("No unavailable shape counted",features.complete_shape.equals(features.g_shape&features.r_shape&features.color))
    raw=visits()
    for b,key in enumerate("gr"):
        xx=raw[raw.band.eq(b)].groupby("parent").mjd.nunique()
        ok(key+" distinct epochs",xx.eq(features[key+"_epochs"]).all())
    # A constant change of snapshot origin has no effect on centered age.
    tr=raw.groupby("parent").trigger.first().loc[m.index]
    near("Common clock shift cancels",(60000-tr)-(60000-tr).mean(),(60700-tr)-(60700-tr).mean())
    stats=read(OUT/"age","registry_AP")
    parts=[]
    for flag,h in m.groupby("registry_screen"):
        delta=ap(h.y,h.final_raw)-ap(h.y,h.baseline_raw)
        parts.append(delta*h.y.sum()/m.y.sum())
    near("Registry-weighted AP via sklearn",sum(parts),stats[stats.arm.eq("difference")&stats.stratum.eq("positive_share_weighted")].value.iloc[0])
    # Direct sklearn sample weights at the empirical population and the actual MDE crossings.
    zlib=library(m);info=grid(*zlib)
    score=np.vstack(zlib); y=np.r_[np.ones(len(zlib[0])),np.zeros(len(zlib[1]))]
    gaps=np.unique(logit(zlib[1][:,0,None])-logit(zlib[0][None,:,0]))
    power=read(OUT/"power","power");trials=read(OUT/"power","outer")
    for ix,(n,p) in enumerate(sample_sizes()):
        design=P["populations"][ix]
        tab=trials[trials.design.eq(design)]
        s=power[power.design.eq(design)&power.method.eq("score_displacement")].iloc[0]
        base,effects=population(zlib,n,p,info)
        w=np.where(y==1,p/len(zlib[0]),(n-p)/len(zlib[1]))
        near(design+" weighted baseline",ap(y,score[:,1],sample_weight=w),base)
        near(design+" unchanged scores",ap(y,score[:,0],sample_weight=w)-base,effects[info[-1]])
        idx=int(np.argmin(abs(effects-s.mde)))
        for k in [idx-1,idx]:
            alpha=(gaps[k-1]+gaps[k])/2
            near(design+" sklearn crossing "+str(k),ap(y,logit(score[:,0])+y*alpha,sample_weight=w)-base,effects[k])
        ok(design+" first detectable crossing",tab.first_index.le(idx).mean()>=.8 and tab.first_index.lt(idx).mean()<.8)
        # Direct 2,000-draw parent resampling at one simulated crossing in each design.
        r0=tab.iloc[0]; k=int(r0.first_index)
        wp,wn=draws(zlib,p,n,np.random.default_rng([SEED,1,ix,0]))
        wm=np.vstack([wp,wn]).T
        ok(design+" inner parent counts",np.all(wm.sum(1)==n))
        from metrics import ranks
        ref=ranks(y.astype(int),score[:,1],wm,"AP")
        for j0 in (k-1,k):
            alpha=(gaps[j0-1]+gaps[j0])/2 if 0<j0<len(gaps) else (-100 if j0<=0 else 100)
            lower=np.nanquantile(ranks(y.astype(int),logit(score[:,0])+y*alpha,wm,"AP")-ref,.025)
            ok(design+" direct percentile boundary "+str(j0),(lower>0)==(j0==k))
        near(design+" direct unshifted percentile",np.nanquantile(ranks(y.astype(int),score[:,0],wm,"AP")-ref,.025),r0.original_lower)
    f=read(OUT/"strat_power","joint_draws")
    ok("Registry simulation support",len(f)==P["simulations"] and f[["valid_stratified","valid_pooled"]].min().min()>=P["min_valid"])
    for rec in pd.concat([power,read(OUT/"strat_power","power")]).itertuples():
        ok(rec.design+" "+rec.method+" MC limits",rec.low<=rec.mde<=rec.high)
    ok("No final run",(not Path("runs/G7").exists()) and (not Path("results/final_predictions.csv").exists()))
    save(out,"checks",checks)
    print(len(checks),"checks passed")
if __name__=="__main__":
    with run("checks") as out:execute(out)
