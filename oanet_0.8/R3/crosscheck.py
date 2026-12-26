"""Independent arithmetic checks on the registered development summaries."""
from work import *
from sklearn.metrics import average_precision_score as ap
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from scipy.stats import spearmanr

def check(out):
    tests=[]
    def ok(name,v):
        require(bool(v),name)
        tests.append(dict(test=name,passed=True))
    def near(name,x,y):
        ok(name,np.allclose(x,y,equal_nan=True,atol=1e-11,rtol=0))
    z,d,m=inputs()
    f=OUT/"sensitivity"; l=OUT/"leakage"; u=OUT/"multiplicity"; ex=OUT/"explanation"
    ok("Retrospective gate",json.loads((l/"result.json").read_text())["report"]==sha(OUT/"lineage/leakage.md"))
    q=read(l,"checks")
    ok("Observation and chronology checks",len(q)==37 and q.passed.all())
    prior=read(LADDER,"AP")
    boot=read(u,"paired_replicates")
    for ep in ["primary","pooled"]:
        tests_h=read(u,"holm").query("endpoint==@ep").set_index("model")
        p=[]
        for arm,field in [("A","A"),("B","raw")]:
            ref=prior.query("model==@arm and population=='matched' and fold=='pooled' and analysis==@ep and metric=='difference'").iloc[0]
            values=boot[ep+"_"+field]-boot[ep+"_ref"]
            near(ep+arm+" original paired limits",[values.iloc[0],*np.percentile(values.iloc[1:],[2.5,97.5])],[ref.value,ref.low,ref.high])
            vals=values.iloc[1:].to_numpy()
            p.append(min(1,2*(1+np.sum(vals<=0))/(len(vals)+1)))
            row=tests_h.loc[arm]
            near(ep+arm+" simple inversion",np.sort(vals)[[24,-25]],[row.low,row.high])
        near(ep+" Holm implementation",multipletests(p,method="holm")[1],tests_h.holm_p)
        draws=boot[[ep+"_A",ep+"_raw"]].to_numpy()-boot[[ep+"_ref"]].to_numpy()
        r=draws[1:]-draws[1:].mean(axis=0)
        w=(draws[0,1]+r[:,1])>(draws[0,0]+r[:,0])
        v=read(u,"optimism").query("endpoint==@ep")
        near(ep+" winner overstatement",np.mean(np.where(w,r[:,1],r[:,0])),v.iloc[0].mean_excess)
        near(ep+" conditional overstatement",r[w,1].mean(),v.iloc[1].mean_excess)
    def delta(q):
        return ap(q.y,q.raw)-ap(q.y,q.ref)
    def weighted(q):
        if any(g.y.nunique()!=2 for _,g in q.groupby("registry_screen")):return np.nan
        return (9*delta(q[~q.registry_screen])+42*delta(q[q.registry_screen]))/51
    inf=read(f,"influence").set_index("parent")
    for p,g in inf.iterrows():
        subset=m.drop(index=p)
        near("Single deletion "+p,[delta(subset),weighted(subset)],[g.pooled_after,g.primary_after])
    for v in read(f,"years").query("population=='matched'").itertuples():
        g=m if v.scenario=="all" else m[m.fold.eq(int(v.scenario[-4:]))==v.scenario.startswith("only")]
        near(v.scenario+v.endpoint,(weighted if v.endpoint=="primary" else delta)(g),v.value)
    near("Strict and matched unflagged",delta(m[~m.registry_screen]),read(f,"sensitivity_ap").query("population=='matched' and axis=='strict'").iloc[0].value)
    candidates=read(f,"Ibc_priority");controls=read(f,"actual_false_calls");high=read(f,"high_scoring_controls")
    known=read(ROOT/"R2/evidence/diagnostics","decisions").query("population=='matched' and model=='B'").set_index("parent")
    ok("All catalog false positives",len(controls)==24 and set(controls.parent)==set(known[known.call&known.y.eq(0)].index))
    ok("Thirty true label priorities",len(candidates)==candidates.parent.nunique()==30 and m.loc[candidates.parent].y.eq(1).all())
    ok("Thirty high-score controls",len(high)==30 and set(high.parent)==set(m[m.y.eq(0)].nlargest(30,"raw").index))
    for g in [controls,high,candidates]:
        ok("Review links "+str(g.oid.iloc[0]),g.broker.str.endswith(tuple(g.oid)).all() and
           (g.TNS=="https://www.wis-tns.org/object/"+g.parent).all() and g.reviewer_status.str.startswith("Pending").all())
    dec=read(ex,"decomposition").set_index("group")
    for name,g in [("all",m),("failed",m[m.bands.lt(2)]),("fitted",m[m.bands.eq(2)])]:
        b=known.loc[g.index]
        a=read(ROOT/"R2/evidence/diagnostics","decisions").query("population=='matched' and model=='original'").set_index("parent").loc[g.index]
        r=dec.loc[name]
        near(name+" gains losses",[(g.y&b.call&~a.call).sum(),(g.y&a.call&~b.call).sum()],[r.gained_hits,r.lost_hits])
        near(name+" AP",delta(g),r.value)
    perm=read(ex,"permutation_draws")
    for r in read(ex,"permutation").itertuples():
        part=perm[(perm.feature==r.feature)&(perm.group==r.group)]
        ok(r.feature+r.group+" count",len(part)==part.permutation.nunique()==100)
        near(r.feature+r.group+" permutation mean",[part.AP_loss.mean(),part.hit_loss.mean()],[r.average_AP_loss,r.average_hit_loss])
    basic=read(LADDER,"basic").set_index("parent").loc[m.index]
    for b in D["bands"]:
        ok(b+" matched epochs equivalent",basic[b+"_detections"].equals(basic[b+"_epochs"]))
    for r in read(f,"calibration").itertuples():
        g=m[m.bands.eq(2)==(r.group=="fitted")]
        def loss(p):
            res=(g[p]-g.y)
            if r.metric=="Brier":return (res**2).mean()
            return res.groupby(np.minimum(np.floor(g[p]*10),9)).sum().abs().sum()/len(g)
        near(r.group+r.metric,loss("platt")-loss("raw"),r.value)
    h=read(f,"reliability")
    h=h[h.n.gt(0)]
    a,b=proportion_confint(h.positive.to_numpy(),h.n.to_numpy(),method="wilson")
    near("Wilson bins",np.c_[a,b],h[["low","high"]].to_numpy())
    save(out,"checks",tests)
    print(len(tests),"checks passed")
if __name__=="__main__":
    with run("verification") as out:check(out)
