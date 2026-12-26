"""Post-screen checks of training threshold feasibility and held-out ranking errors. No tuning."""
from core103 import *
from cal103 import key,candidate,raw_data,roles,applycal
from score import groups
from scipy.stats import binomtest
def feasibility(y,s):
    order=np.argsort(-s,kind="stable")
    ends=np.r_[np.diff(s[order])!=0,True]
    t=y[order]==2
    tp=np.cumsum(t)[ends]
    fp=np.cumsum(~t)[ends]
    rec=tp/sum(t)
    rate=fp/sum(~t)
    pp=.083*rec/(.083*rec+.917*rate)
    budget=rate<=.02
    qualify=budget&(pp>=.70)&(tp>0)
    return dict(n=len(y),Ibc=sum(t),max_TP_at_budget=max(tp[budget],default=0),
         max_precision_083=max(pp[budget],default=0.),eligible_thresholds=sum(qualify),
         top_TP=max(tp[qualify],default=0),top_FP=fp[qualify][np.argmax(tp[qualify])] if qualify.any() else 0)
def main():
    checkseal()
    h,x,y,tr,te,f=roster()
    q=h.Q_D.values
    cfg=json.loads((R/"policies.json").read_text())
    rows=[]
    for fam in D["families"]:
        for view in ("blind","base"):
            data=raw_data((fam,"preserve",view),h,tr,te)
            name=candidate(fam,view)
            _,t=roles(f[tr],-1)
            if view!="blind":t&=h.redshift.gt(0).values[tr]
            p=applycal(data["oof"][1,t],q[tr[t]],"partial",cfg[name]["params"])
            for b in (0,1):
                j=q[tr[t]]==b
                m=feasibility(y[tr[t]][j],p[j,2])
                limit=cfg[name]["cut"][b]
                assert (limit>1)==(m["eligible_thresholds"]==0)
                rows.append(dict(family=fam,view=view,group=["sparse","well"][b],cut=limit,**m))
    pd.DataFrame(rows).to_csv(R/"feasibility.csv",index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    h,y=B.join_labels(h,y,te)
    tests=groups(h,y,te)
    tests.update(sparse=tests["usable"]&~q[te],well=tests["usable"]&q[te])
    samples={"history":(tr,{"original":h.original.values[tr],"dated":np.ones(len(tr),bool),
              "original_sparse":~q[tr]&h.original.values[tr]}),
              "later":(te,{g:tests[g] for g in ("usable","sparse","well","matched","extra")})}
    details=[]
    with np.load(R/"forecast.npz",allow_pickle=False) as a:
        p,d,names=a["p"],a["d"],a["keys"]
        for fam in D["families"]:
            for view in ("blind","base"):
                for arm,name in [("control",key(fam,view=view)),("challenger",candidate(fam,view))]:
                    k=list(names).index(name)
                    for cohort,(indices,sets) in samples.items():
                        offset=0 if cohort=="history" else len(tr)
                        for g,take in sets.items():
                            j=np.flatnonzero(take)
                            t=y[indices[j]]
                            pp=p[k,offset+j]
                            calls=d[k,offset+j]
                            real=t==2
                            missed=real&(calls!=2)
                            top=pp.argmax(1)
                            tp=sum(real&(calls==2))
                            bounds=binomtest(int(tp),int(sum(real))).proportion_ci()
                            details.append(dict(cohort=cohort,group=g,view=view,family=fam,arm=arm,Ibc=sum(real),TP=tp,
                                recall_lower=bounds.low,recall_upper=bounds.high,missed_top_Ibc=sum(missed&(top==2)),
                                missed_top_II=sum(missed&(top==1)),missed_top_Ia=sum(missed&(top==0)),
                                lost_to_II=sum(real&(pp[:,2]<=pp[:,1])),lost_to_Ia=sum(real&(pp[:,2]<=pp[:,0])),
                                rank_TP_at_2pct=round(B.curve(t,pp[:,2])[2]*sum(real))))
    pd.DataFrame(details).to_csv(R/"ranking_errors.csv",index=False)
if __name__=="__main__":main()
