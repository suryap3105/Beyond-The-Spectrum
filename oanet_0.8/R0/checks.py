"""Independent calculations on cached scores and synthetic ties, without fitting."""
from core import *
from transfer import pair,leverage
from sklearn.metrics import average_precision_score as sk_ap
from statsmodels.stats.proportion import proportion_confint
import re
def check(t,out):
    results=[]
    def ok(name,yes):
        require(yes,name);results.append(dict(check=name,status="pass"))
    def near(name,a,b):ok(name,np.allclose(a,b,rtol=0,atol=1e-12))
    def direct(g,w=None):
        return np.array([sk_ap(g.y,g[k],sample_weight=w) for k in ("final_raw","baseline_raw")])
    toy=pd.DataFrame(dict(y=[1,0,0,1,1,0],final_raw=[.6,.6,.6,.2,.9,.8],baseline_raw=[.3,.2,.9,.9,.1,.1]))
    w=np.array([[1,1,1,1,1,1],[0,0,0,1,3,2],[2,1,0,1,1,1]])
    a,b,_=pair(toy,w)
    near("Synthetic precision with ties and absent score levels",np.c_[a.sum(1),b.sum(1)],[direct(toy,v) for v in w])
    near("Tied-score deletions",leverage(toy),[np.subtract(*direct(toy.drop(i))) for i in toy.index])
    dev=t[t.fold.isin(C["years"])].sort_index()
    matched=dev[dev.unmatched_exact]
    ok("2019 isolated from both contrasts",dev.fold.ge(2020).all() and matched.fold.ge(2020).all())
    tab=read(out,"AP")
    pos=read(out,"positive_contributions")
    for name,z in (("full",dev),("matched",matched)):
        val=tab[tab.scope.eq(name)].set_index("arm")
        x=direct(z)
        near(name+" ranking AP via sklearn",val.loc[["augmented","Villar"],"value"],x)
        near(name+" sum of positive terms",pos[pos.scope.eq(name)].value.sum(),np.subtract(*x))
        ok(name+" positive identities",set(pos.loc[pos.scope.eq(name),"parent"])==set(z[z.y.eq(1)].index))
        # Check paired resampling with direct duplicated indices rather than parent weights.
        rng=np.random.default_rng(C["seed"])
        raw=np.stack([np.array(direct(z.iloc[rng.integers(len(z),size=len(z))])) for _ in range(C["draws"])])
        near(name+" paired 95% limits via duplicate indices",val.loc["gain",["low","high"]].to_numpy(float),
             np.quantile(raw[:,0]-raw[:,1],[.025,.975]))
    terms=read(out,"AP_bridge").set_index("term").value
    near("Additive transfer identity",terms.removed_positive_mass+terms.renormalization+terms.ranking_change,
         np.subtract(*direct(matched))-np.subtract(*direct(dev)))
    near("Nested ranking identity",terms.controls_removed_first+terms.remaining_positives_removed,terms.ranking_change)
    lev=read(out,"full_leverage").set_index("parent")
    for k,row in lev.iloc[[0,1,len(lev)//2,-1]].iterrows():
        near("Direct single deletion "+k,row.gain_without_parent,np.subtract(*direct(dev.drop(k))))
    blocks=read(out,"tie_blocks");members=read(out,"tie_members")
    ok("Every tie membership reconciled",members.groupby("block").size().eq(blocks.set_index("block")["size"]).all())
    ok("Every tie has one label per parent",not members.duplicated(["block","parent"]).any())
    ok("Support categories exhaust each tie",blocks[C["groups"]].sum(axis=1).eq(blocks["size"]).all())
    summ=read(out,"tie_summary")
    for col in ("final_raw","final_prob","baseline_raw"):
        r=summ[summ.scope.eq("primary_2020_23")&summ.score.eq(col)&summ.support.eq("all")].iloc[0]
        by=dev[col].duplicated(keep=False)
        ok(col+" blocks and mass",int(by.sum())==r.mass and dev.loc[by,col].nunique()==r.blocks)
    prior=read(out,"prior_members")
    ok("Proposed boundary includes entire tied block",prior.relation.eq("equal").eq(
        prior.mapped_by_proposed_map.eq(json.loads(Path(I["candidate"]).read_text())["final"]["cutoff"])).all())
    ok("Embargoed prior only",set(prior.parent)==set(dev[dev.fold.eq(2023)&dev["last"].lt(before(2024))].index))
    s=read(out,"fit_failures")
    ok("Failure reasons",s.failed.eq(s[["few_epochs","nonconvergence","nonphysical"]].sum(axis=1)).all())
    ok("Every observed failure rate verified with statsmodels",
       all(np.allclose(wilson(r.failed,r.N),proportion_confint(r.failed,r.N,method="wilson"),rtol=0,atol=1e-12) for r in s.itertuples()))
    f=read(out,"control_flags")
    ok("Matched control identity",set(f[f.fold.isin(C["years"])&f.screen_step.eq("matched")].parent)==set(matched[matched.y.eq(0)].index))
    ok("Selection has no new registry veto",dev.unmatched_exact.equals(~(dev.model_screen|dev.near_record)))
    h=read(out,"grid_history")
    ok("All fitted settings accounted for",h.groupby(["arm","year"]).selected.sum().eq(1).all())
    for name in ("development_paths.md","R0_report.md"):
        links=re.findall(r"\]\(([^)]+)\)",(out/name).read_text(encoding="utf8"))
        for link in links:
            if link.startswith("https://"):continue
            dest=ROOT/link[6:] if link.startswith("../../") else out/link
            require(dest.is_file() or link=="checks.csv","Broken link "+link)
        ok(name+" links",bool(links))
    save(out,"checks",results)
    print(len(results),"verification checks passed",flush=True)
