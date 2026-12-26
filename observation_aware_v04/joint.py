"""Synthetic joint operating characteristics. Every trial uses the frozen v1.0.2 functions."""
from base4 import *
sys.path.insert(0,str(Q))
import design
from scipy.special import ndtri,ndtr
from scipy.stats import beta,ks_2samp
from collections import Counter
SCENARIOS=("reference","strong","observed_sizes","large_blocks","unresolved","hidden_linkage",
           "survey_shift","cadence_shift","historical_mix","ties","low_accrual","joint_adverse","no_effect")
N=200
SEED=4017

def host_proxy():
    with (ONE/"public/sdsssn_master.dat2").open() as f:
        j=next(f).split().index("objIDHost")
        hosts=[r[j] for r in map(str.split,f)]
    c=Counter(x for x in hosts if x.isdigit() and int(x)>0)
    sizes=Counter(c.values())
    assert sizes=={1:8880,2:62,4:1}
    return np.array([sizes[k] for k in [1,2,4]])/len(c)

def hosts(rng,n,layout,prior):
    if layout=="observed_sizes":
        size=rng.choice([1,2,4],size=n,p=prior)
        return np.repeat(np.arange(n),size)[:n]
    cap={"large_blocks":10,"hidden_linkage":10,"joint_adverse":2}.get(layout,1)
    return np.arange(n)//cap

def draw(i,scenario,prior):
    rng=lambda k:np.random.default_rng([SEED,i,k])
    low=scenario=="low_accrual"
    nc,np_,nn=(rng(1).poisson([1480,95,2100]) if low else (1500,180,2200))
    posmix=np.array([62,88,49,26,7])/232 if scenario in ("historical_mix","joint_adverse") else [.30,.30,.15,.10,.15]
    cats=rng(2).choice(5,size=np_,p=posmix)
    shift=scenario in ("survey_shift","joint_adverse")
    cad=scenario in ("cadence_shift","joint_adverse")
    def build(prefix,positive,negative,phase):
        n=positive+negative
        h=hosts(rng(phase),n,scenario,prior)
        z=rng(phase+1).standard_normal((n,2))
        common=rng(phase+2).standard_normal((n,2))[h]
        z=np.sqrt(.65)*common+np.sqrt(.35)*z
        rho=np.where(np.arange(n)<positive,.95,.92)
        z[:,1]=rho*z[:,0]+np.sqrt(1-rho**2)*z[:,1]
        tags=rng(phase+3).choice(7,size=negative,p=[.57,.03,.04,.22,.04,.07,.03])
        gap=rng(phase+4).lognormal(np.log(1 if cad and prefix=="q" else 2.5),.3,negative)
        if prefix=="q":
            target=.9 if scenario=="strong" else .18 if scenario=="no_effect" else .70
            z[:positive]+=ndtri([.18,target])-ndtri(design.LIMIT)
            z[:positive]+=np.array([-.12,-.12,.28,.08,.02])[cats,None]
            if shift:z[positive:,1]+=.25
            if cad:z[positive:,1]+=np.where(np.isin(tags,[2,3,4,5,6]),.35,.1)
        if scenario=="ties":z=np.round(z*2)/2
        exposed=np.arange(n) if scenario=="hidden_linkage" else h
        verified=np.ones(n,bool)
        if scenario in ("unresolved","joint_adverse"):
            verified=rng(phase+5).random(n)>=.002
        if scenario=="joint_adverse":z=np.round(z*4)/4
        labels=np.r_[np.array(design.POSITIVES)[cats[:positive]],np.array(design.P["negative_types"])[tags]]
        d=pd.DataFrame(dict(parent=[prefix+str(j) for j in range(n)],host=[prefix+str(j) for j in exposed],
           host_verified=verified,regime="synthetic_constant_label",subtype=labels,H=z[:,0],B=z[:,1]))
        return d,gap,int(np.bincount(h[positive:]).max())
    a,g0,t0=build("c",1,nc,10)
    q,g1,t1=build("q",np_,nn,20)
    # A stable nominal regime can hide actual shifts. Audit separately from the sealed decision.
    r=design.evaluate(a,q)
    x,y=a.B.values[1:],q.B.values[np_:]
    ks=ks_2samp(x,y,method="asymp").statistic
    quantile_gap=float(np.quantile(y,.99)-np.quantile(x,.99))
    ratio=np.median(g1)/np.median(g0)
    alarm=bool(ks>.08 or abs(quantile_gap)>.35 or not .75<=ratio<=1.33333334)
    lock=r["calibration"]
    passed=r["status"]=="DESIGN_CRITERIA_MET"
    assert not r["approval"] and not r["promotion"]
    floors=np.all(np.bincount(cats,minlength=5)>=[30,30,15,10,15])
    record=dict(scenario=scenario,trial=i,positive=np_,negative=nn,calibration_n=nc,
        true_cal_block=t0,true_test_block=t1,declared_cal_block=lock["b"],unknown_cal=lock["unknown"],
        unknown_eval=int((~q.host_verified).sum()),rank=lock["rank"],calibrated=lock["rank"]>0,
        floors=floors,status=r["status"],joint=passed,drift_alarm=alarm,ks=ks,
        q99_gap=quantile_gap,cadence_ratio=ratio,pass_without_flag=passed and not alarm)
    if lock["rank"]:
        record.update(ties=lock["B"]["ties"],strict_above=lock["B"]["strict_above_all"],
          sensitivity=r["TP"]/np_,FPR=r["FP"]/nn,upper_FPR=r["FPR"][1],
          precision_lower=r["standardized_precision"][0],**{"check_"+k:v for k,v in r["checks"].items()})
        if scenario not in ("ties","joint_adverse","cadence_shift"):
            truth=ndtr((.25 if shift else 0)-lock["B"]["cut"])
            record.update(true_negative_risk=truth,calibration_overrun=truth>design.LIMIT,
                          FPR_undercoverage=truth>r["FPR"][1])
    return record

def run(folder,n=N):
    check()
    prior=host_proxy()
    folder.mkdir()
    allrows=[]
    for scenario in SCENARIOS:
        rows=[draw(i,scenario,prior) for i in range(n)]
        allrows.extend(rows)
        print(scenario,sum(x["joint"] for x in rows),sum(x["calibrated"] for x in rows),flush=True)
    tr=pd.DataFrame(allrows)
    write(folder/"trials.csv.gz",tr)
    results=[];components=[]
    for s,g in tr.groupby("scenario",sort=False):
        k=int(g.joint.sum())
        results.append(dict(scenario=s,trials=n,calibrated=g.calibrated.sum(),floors=g.floors.sum(),
            incomplete=g.status.eq("INCOMPLETE").sum(),fail=g.status.eq("FAIL").sum(),met=k,
            joint=k/n,mc_low=beta.ppf(.025,k,n-k+1) if k else 0,mc_high=beta.ppf(.975,k+1,n-k) if k<n else 1,
            mean_FPR_if_calibrated=g.FPR.mean(),mean_TPR_if_calibrated=g.sensitivity.mean(),
            drift_flags=g.drift_alarm.sum(),met_no_flag=g.pass_without_flag.sum()))
        for col in [c for c in tr if c.startswith("check_")]+["calibration_overrun","FPR_undercoverage"]:
            z=g[col].dropna()
            components.append(dict(scenario=s,test=col,evaluable=len(z),true_count=int(z.sum()) if len(z) else None))
    write(folder/"summary.csv",results)
    write(folder/"components.csv",components)

if __name__=="__main__":run(Path(sys.argv[1]))
