from learning import *
from evaluation import readarm,merge,sample,interval_string,reliability_plot
from g4_amendment import ORDER,ranking_decision,calibration_decision,pool_predictions,calibration_losses
from protocol import calls,reliability,summarize,weights
from metrics import fmt,prop

def history(step):
    a=[];opts=[];incumbent="villar"
    for i,key in enumerate(ORDER[:step]):
        row=json.loads((OUT/f"step_{key}.json").read_text())
        assert row["incumbent"]==incumbent and row["attempt"]==key
        a.append(row)
        if row["decision"]=="keep":opts.append(key);incumbent=key
    return a,opts,incumbent

def record(a,row):
    write(OUT/("step_"+row["attempt"]+".json"),json.dumps(row,indent=2))
    save(pd.DataFrame([*a,row]),"phase6_ladder.csv")
    print(row,flush=True)

def challenge(step):
    a,opts,champ=history(step)
    key=ORDER[step]
    row=dict(attempt=key,incumbent=champ)
    if key=="host":
        return record(a,dict(**row,decision=ranking_decision(ORDER[:step],key,{}),status="skipped"))
    evaluate(key,[*opts,key])
    t=merge([champ,key])
    m,o=sample(key,t,[champ,key],champ)
    p=m[(m.group=="primary")&(m.metric=="AP")]
    d=p[(p.arm==key)&(p.comparison!="estimate")].iloc[0]
    stats=d.to_dict()
    decision=ranking_decision(tuple(v["attempt"] for v in a),key,stats)
    dr=pd.read_csv(OUT/(key+"_deletion.csv")).set_index("arm").loc[key]
    def estimate(name):return p[(p.arm==name)&(p.comparison=="estimate")].iloc[0]["summary"]
    record(a,dict(**row,status="tested",options=" ".join([*opts,key]),decision=decision,AP=estimate(key),
        previous_AP=estimate(champ),paired_AP=d["summary"],adjusted99=fmt(d.value,[d.low99,d.high99]),
        valid=int(d.valid),minimum_deletion=float(dr.min_delta),maximum_deletion=float(dr.max_delta)))

def calibrate():
    a,opts,champ=history(4)
    t=read_features()
    s=readarm(champ)
    pieces=[]
    for year,z in s.groupby("fold"):
        fit,_=sets(t,year)
        held=previous(fit,s)
        cal,cut=policy(held,True)
        row=z.copy()
        row["platt"]=transform(z.raw,cal)
        row["mapped_cut"]=cut
        row["mapped_call"]=row.platt>=cut
        row["prior_N"]=len(held)
        row["changed_map"]=cal is not None
        row["clipped"]=(z.raw.lt(.0001)|z.raw.gt(.9999))&(cal is not None)
        row["slope"]=cal[0] if cal else np.nan
        row["intercept"]=cal[1] if cal else np.nan
        pieces.append(row)
    z=pd.concat(pieces).reset_index().sort_values("parent")
    p,_=pool_predictions(z)
    keep,d=calibration_decision(p[["parent","y","raw","platt"]])
    losses=[];bins=[];counts=[]
    for tag,g in [("primary",p),("all_years",z)]+[(str(k),v) for k,v in z.groupby("fold")]:
        y=g.y.to_numpy()
        for arm in ["raw","platt"]:
            v=g[arm].to_numpy()
            draws=[calibration_losses(y,v,w) for w in weights(len(g))]
            for metric in ["Brier","ECE"]:
                stats=summarize(np.concatenate([item[metric] for item in draws]))
                losses.append(dict(group=tag,arm=arm,metric=metric,**stats,summary=fmt(stats["value"],[stats["low"],stats["high"]])))
            bins.append(reliability(y,v).assign(group=tag,arm=arm))
            stats=calls(y,g["call" if arm=="raw" else "mapped_call"].to_numpy())
            counts.append(dict(group=tag,arm=arm,**stats))
        if tag!="primary":_,diff=calibration_decision(g[["parent","y","raw","platt"]])
        else:diff=d
        for metric,stats in diff.items():
            losses.append(dict(group=tag,arm="mapped_minus_raw",metric=metric,**stats,
                               summary=fmt(stats["value"],[stats["low"],stats["high"]])))
    table=pd.concat(bins)
    save(table,"calibration_bins.csv")
    save(pd.DataFrame(counts),"calibration_calls.csv")
    save(pd.DataFrame(losses),"calibration.csv")
    save(z,"calibration_predictions.csv")
    for k,sub in table.groupby("group"):
        reliability_plot(sub,"Ibc reliability · "+k,"reliability_"+k)
    record(a,dict(attempt="platt",incumbent=champ,decision="keep" if keep else "reject",status="calibration only",
          Brier=fmt(d["Brier"]["value"],[d["Brier"]["low"],d["Brier"]["high"]]),
          ECE=fmt(d["ECE"]["value"],[d["ECE"]["low"],d["ECE"]["high"]])))
    write(OUT/"chosen.json",json.dumps(dict(champion=champ,options=opts,calibrate=keep),indent=2))

if __name__=="__main__":
    approved()
    i=int(sys.argv[1])
    with run(6,f"6.{i}",PLAN):
        if i in [1,2,3,4]:challenge(i-1)
        elif i==5:calibrate()
        else:raise ValueError("Unregistered attempt")
