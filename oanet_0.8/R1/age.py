"""Age from discovery proxy. No source-specific historical membership time is inferred."""
from base import *
import statsmodels.api as sm
from transfer import pair
import warnings
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

def origin(out):
    log=pd.read_csv("runs/RUNLOG.csv",dtype=str)
    log=log[log.outcome.eq("ok")]
    # The successful pre-lock reproduction is separately logged using the frozen code revision.
    replay=log[log.task.eq("extended-prior")&log.commit.str.startswith("80e8df8b")].iloc[-1]
    original=log[log.task.eq("extended-prior")&log.utc.lt(replay.utc)].iloc[-1]
    init=log[log.task.eq("3.5")&log.utc.lt(original.utc)].iloc[-1]
    times=[dict(stage=k,utc=r.utc,commit=r.commit,source_as_of="unknown") for k,r in
           [("initial backfill join",init),("last original extended screen",original),("clean replay",replay)]]
    times.append(dict(stage="receipt creation",utc=receipt()["utc"],commit=receipt()["commit"],source_as_of="unknown"))
    save(out,"chronology",times)
    require(original.utc<replay.utc<receipt()["utc"],"Source chronology")
    return (pd.Timestamp(original.utc)-pd.Timestamp("1858-11-17",tz="UTC"))/pd.Timedelta(days=1)

def slope(g,adjusted,controls):
    x=pd.DataFrame({"age":g.age-g.age.mean()},index=g.index)
    if adjusted:
        if controls:x["II"]=g.family.eq("II").astype(int)
        x["Fink"]=g.source.eq("Fink").astype(int)
    x=sm.add_constant(x,has_constant="add")
    if np.linalg.matrix_rank(x)<x.shape[1]:return dict(status="rank deficient")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",PerfectSeparationWarning)
            model=sm.GLM(g.registry_screen.astype(int),x,family=sm.families.Binomial()).fit(cov_type="HC1")
        lo,hi=np.exp(model.conf_int().loc["age"])
        odds=np.exp(model.params["age"])
        if not (model.converged and np.isfinite([odds,lo,hi]).all()):return dict(status="not estimable")
        return dict(status="ok",OR=odds,low=lo,high=hi,summary=ci(odds,lo,hi,3),p=model.pvalues["age"],coefficient=model.params["age"])
    except (np.linalg.LinAlgError,PerfectSeparationWarning,ValueError) as e:return dict(status=type(e).__name__)

def boot_scores(z,seed):
    g=z.sort_index()
    a=[];b=[]
    for w in weights(len(g),seed,NBOOT):
        e,v,_=pair(g,w)
        a.extend(e.sum(axis=1));b.extend(v.sum(axis=1))
    a=np.array(a);b=np.array(b)
    return np.stack([a,b,a-b])

def registry_ap(z):
    rows=[]; total=0
    for ix,exposed in enumerate([False,True]):
        g=z[z.registry_screen.eq(exposed)]
        est=boot_scores(g,SEED+1+ix)
        weight=g.y.sum()/z.y.sum()
        total=total+weight*est
        for arm,v in zip(("augmented","baseline","difference"),est):
            rows.append(dict(stratum="registry" if exposed else "no_registry",N=len(g),Ibc=int(g.y.sum()),weight=weight,
                 arm=arm,**estimate(v)))
    for arm,v in zip(("augmented","baseline","difference"),total):
        rows.append(dict(stratum="positive_share_weighted",N=len(z),Ibc=int(z.y.sum()),weight=1,arm=arm,**estimate(v)))
    return rows

def analyze(out):
    t,full,m=development()
    clock=origin(out)
    v=visits()
    trigger=v.groupby("parent").trigger.first()
    require(trigger.eq(v.groupby("parent").mjd.min()).all(),"First detection mismatch")
    estimates=[];calendar=[];ages=[]
    for name,z in scopes(full,m):
        z=z.assign(age=(clock-trigger.reindex(z.index))/365.25)
        for family,controls,g in [("controls",True,z[z.y.eq(0)]),("Ibc",False,z[z.y.eq(1)])]:
            for adjust in (False,True):
                estimates.append(dict(population=name,sample=family,N=len(g),Ibc=int(g.y.sum()),exposed=int(g.registry_screen.sum()),
                    exposure=rate(g.registry_screen.sum(),len(g)),adjusted=adjust,**slope(g,adjust,controls)))
            for year,f in [("all",g),*g.groupby("fold")]:
                for flag,s in f.groupby("registry_screen"):
                    ages.append(dict(population=name,group=family,fold=year,registry=flag,N=len(s),Ibc=int(s.y.sum()),
                       min_age=s.age.min(),median_age=s.age.median(),max_age=s.age.max()))
        for year,g in z.groupby("fold"):
            for family,a in [("controls",g[g.y.eq(0)]),*g.groupby("family")]:
                x=a.registry_screen
                calendar.append(dict(population=name,year=year,family=family,N=len(a),Ibc=int(a.y.sum()),
                    exposure=rate(x.sum(),len(a)),registry=int(x.sum()),backfill=int(a.identity_registry.sum()),
                    recruitment=int(a.v07_registry.sum()),both=int((a.identity_registry&a.v07_registry).sum()),
                    other_union_only=int((x&~(a.identity_registry|a.v07_registry)).sum())))
    df=pd.DataFrame(estimates)
    primary=df[df.population.eq("matched")&df["sample"].eq("controls")&df.adjusted].iloc[0]
    triggered=bool(primary.status=="ok" and primary.low>1)
    save(out,"age_models",df);save(out,"age_ranges",ages);save(out,"calendar",calendar)
    save(out,"registry_AP",registry_ap(m))
    write(out/"rule.json",json.dumps(dict(age_triggered=triggered,identified_source_lag=False,
       primary="matched stratified and matched pooled guard" if triggered else "matched pooled",
       snapshot_date_development=None,snapshot_date_lock=None,possible_selection_leakage=True),indent=2))
    print(df[["population","sample","N","Ibc","adjusted","status","summary","p"]].to_string(index=False))
    print("Stratification flag",triggered,flush=True)

if __name__=="__main__":
    with run("age") as out:analyze(out)
